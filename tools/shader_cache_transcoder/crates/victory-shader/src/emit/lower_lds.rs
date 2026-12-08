//! Lowering of LDS instructions and shared-memory atomic operations.

use super::{EXEC, Lower, Why};
use crate::emit::bitcode::{Attr, Bin, Term, V, pred};
use crate::emit::shader::flags;
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Reg, Value};
use crate::native::StageIo;

/// Historical facial compute-graph / blend-shape LDS repair candidates (16-hex
/// BLAKE3 container prefixes). Membership permits conservative extent inference;
/// it does not establish that every access beyond metadata is legitimate.
const FACE_PROGRAMS: [&str; 25] = [
    "38a65783327c30b6", "60c4f9d76c3aed89", "3eed5349508763fb", "25c0eac2493ca478",
    "f8425d3c03df62a0", "44679bc29abcf17a", "d603b4c3b6505026", "3931481a3e2ff49f",
    "7031554d409c394f", "e72489e94f2e167a", "e52a6557e730c889", "c41ee78453b1eed8",
    "fcbb2e25040a325b", "24a83bd1f400880f", "6b1ec09dad51d662", "95efe597345a9e17",
    "e45172602f6280b6", "0709e8356abd9082", "e4576c6eca0f8ce3", "6831220e1ed5878f",
    "433e7b2c5496ceea", "7de0f9db96ddd295", "3d65925d7cd4a39a", "7ae4af7c4309b836",
    "e4a7e088c7780ce8",
];

thread_local! {
    /// The 16 lowercase hex digits of the container being translated on this thread.
    static PROGRAM: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
    /// Number of LDS accesses clamped for the current program.
    static CLAMPED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// Whether the clamped LDS accesses belonged to a mesh shader.
    static CLAMPED_MESH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) mod lower_lds_tests {
    thread_local! {
        pub(crate) static TEST_LDS_BOUNDS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
        pub(crate) static TEST_LDS_MESH_FREE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
        pub(crate) static TEST_LDS_BOUNDS_EXEMPT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
        pub(crate) static TEST_LDS_FIRST_INIT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    }
}

/// Runs `f` with `hash` (first 16 hex digits of the container's BLAKE3 digest)
/// active as the thread-local program identity for per-program policies such as
/// [`lds_bounds_exempt`]. Restores the previous program and counters on exit or
/// unwind.
pub fn with_program<T>(hash: &str, f: impl FnOnce() -> T) -> T {
    struct Guard {
        prev_program: String,
        prev_clamped: u32,
        prev_mesh: bool,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            PROGRAM.with(|p| *p.borrow_mut() = std::mem::take(&mut self.prev_program));
            CLAMPED.set(self.prev_clamped);
            CLAMPED_MESH.set(self.prev_mesh);
        }
    }
    let normalized = hash.trim().to_ascii_lowercase();
    let prev_program = PROGRAM.with(|p| std::mem::replace(&mut *p.borrow_mut(), normalized));
    let _guard = Guard {
        prev_program,
        prev_clamped: CLAMPED.replace(0),
        prev_mesh: CLAMPED_MESH.replace(false),
    };
    f()
}

/// Returns the thread-local program hash set by [`with_program`], or empty if unset.
pub(crate) fn current_program() -> String {
    PROGRAM.with(|p| p.borrow().clone())
}

/// Returns how many LDS accesses used the strict metadata-bound policy during
/// the current [`with_program`] scope. Repaired extents still have runtime guards.
pub fn lds_clamped() -> u32 {
    CLAMPED.get()
}

/// Returns whether clamped LDS accesses in the current [`with_program`] scope were in a mesh shader.
pub fn lds_clamped_mesh() -> bool {
    CLAMPED_MESH.get()
}

/// Returns whether `hash` (16 lowercase hex chars) is in the built-in facial compute
/// shader LDS-bounds exemption list.
pub fn is_default_face_program(hash: &str) -> bool {
    FACE_PROGRAMS.iter().any(|&p| p.eq_ignore_ascii_case(hash))
}

/// Pure-Rust BLAKE3-256 first-16-hex-char prefix (matches `blake3::hash(bytes).to_hex()[..16]`).
pub fn blake3_hash16(input: &[u8]) -> String {
    const IV: [u32; 8] = [
        0x6A09_E667, 0xBB67_AE85, 0x3C6E_F372, 0xA54F_F53A,
        0x510E_527F, 0x9B05_688C, 0x1F83_D9AB, 0x5BE0_CD19,
    ];
    const MSG_PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
    const CHUNK_START: u32 = 1 << 0;
    const CHUNK_END: u32 = 1 << 1;
    const PARENT: u32 = 1 << 2;
    const ROOT: u32 = 1 << 3;
    const CHUNK_LEN: usize = 1024;
    const BLOCK_LEN: usize = 64;

    #[inline]
    fn g(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
        s[a] = s[a].wrapping_add(s[b]).wrapping_add(mx);
        s[d] = (s[d] ^ s[a]).rotate_right(16);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] = (s[b] ^ s[c]).rotate_right(12);
        s[a] = s[a].wrapping_add(s[b]).wrapping_add(my);
        s[d] = (s[d] ^ s[a]).rotate_right(8);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] = (s[b] ^ s[c]).rotate_right(7);
    }

    fn compress(cv: &[u32; 8], block: &[u32; 16], counter: u64, block_len: u32, flags: u32) -> [u32; 16] {
        let mut s = [
            cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
            IV[0], IV[1], IV[2], IV[3], counter as u32, (counter >> 32) as u32, block_len, flags,
        ];
        let mut m = *block;
        for r in 0..7 {
            g(&mut s, 0, 4, 8, 12, m[0], m[1]);
            g(&mut s, 1, 5, 9, 13, m[2], m[3]);
            g(&mut s, 2, 6, 10, 14, m[4], m[5]);
            g(&mut s, 3, 7, 11, 15, m[6], m[7]);
            g(&mut s, 0, 5, 10, 15, m[8], m[9]);
            g(&mut s, 1, 6, 11, 12, m[10], m[11]);
            g(&mut s, 2, 7, 8, 13, m[12], m[13]);
            g(&mut s, 3, 4, 9, 14, m[14], m[15]);
            if r < 6 {
                let mut next = [0u32; 16];
                for i in 0..16 {
                    next[i] = m[MSG_PERM[i]];
                }
                m = next;
            }
        }
        for i in 0..8 {
            s[i] ^= s[i + 8];
            s[i + 8] ^= cv[i];
        }
        s
    }

    fn words_from_block(bytes: &[u8]) -> [u32; 16] {
        let mut padded = [0u8; BLOCK_LEN];
        padded[..bytes.len()].copy_from_slice(bytes);
        let mut w = [0u32; 16];
        for (i, chunk) in padded.chunks_exact(4).enumerate() {
            w[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        w
    }

    struct Output {
        cv: [u32; 8],
        block: [u32; 16],
        counter: u64,
        block_len: u32,
        flags: u32,
    }
    impl Output {
        fn chaining_value(&self) -> [u32; 8] {
            let out = compress(&self.cv, &self.block, self.counter, self.block_len, self.flags);
            let mut cv = [0u32; 8];
            cv.copy_from_slice(&out[..8]);
            cv
        }
        fn root_first_8_bytes(&self) -> [u8; 8] {
            let out = compress(
                &self.cv,
                &self.block,
                0,
                self.block_len,
                self.flags | ROOT,
            );
            let mut bytes = [0u8; 8];
            bytes[..4].copy_from_slice(&out[0].to_le_bytes());
            bytes[4..8].copy_from_slice(&out[1].to_le_bytes());
            bytes
        }
    }

    fn chunk_output(chunk: &[u8], chunk_counter: u64) -> Output {
        let mut cv = IV;
        if chunk.is_empty() {
            return Output {
                cv,
                block: [0u32; 16],
                counter: chunk_counter,
                block_len: 0,
                flags: CHUNK_START | CHUNK_END,
            };
        }
        let mut pos = 0usize;
        let mut blocks_compressed = 0u32;
        while chunk.len() - pos > BLOCK_LEN {
            let block = words_from_block(&chunk[pos..pos + BLOCK_LEN]);
            let flags = if blocks_compressed == 0 { CHUNK_START } else { 0 };
            let out = compress(&cv, &block, chunk_counter, BLOCK_LEN as u32, flags);
            cv.copy_from_slice(&out[..8]);
            pos += BLOCK_LEN;
            blocks_compressed += 1;
        }
        let rem = &chunk[pos..];
        let mut flags = CHUNK_END;
        if blocks_compressed == 0 {
            flags |= CHUNK_START;
        }
        Output {
            cv,
            block: words_from_block(rem),
            counter: chunk_counter,
            block_len: rem.len() as u32,
            flags,
        }
    }

    fn parent_output(left: [u32; 8], right: [u32; 8]) -> Output {
        let mut block = [0u32; 16];
        block[..8].copy_from_slice(&left);
        block[8..].copy_from_slice(&right);
        Output {
            cv: IV,
            block,
            counter: 0,
            block_len: BLOCK_LEN as u32,
            flags: PARENT,
        }
    }

    let mut cv_stack: Vec<[u32; 8]> = Vec::new();
    let total_chunks = if input.is_empty() { 1 } else { input.len().div_ceil(CHUNK_LEN) };
    let mut chunk_idx = 0u64;
    let last_output = loop {
        let start = (chunk_idx as usize) * CHUNK_LEN;
        let end = (start + CHUNK_LEN).min(input.len());
        let out = chunk_output(&input[start..end], chunk_idx);
        chunk_idx += 1;
        if (chunk_idx as usize) == total_chunks {
            break out;
        }
        let mut new_cv = out.chaining_value();
        let mut total = chunk_idx;
        while total & 1 == 0 {
            let left = cv_stack.pop().unwrap();
            new_cv = parent_output(left, new_cv).chaining_value();
            total >>= 1;
        }
        cv_stack.push(new_cv);
    };

    let mut root = last_output;
    while let Some(left) = cv_stack.pop() {
        root = parent_output(left, root.chaining_value());
    }

    let mut hex = String::with_capacity(16);
    for b in root.root_first_8_bytes() {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

enum ExemptList {
    All,
    Set(std::collections::HashSet<String>),
}

fn parse_exempt_list(value: Option<&str>) -> ExemptList {
    let Some(raw) = value else {
        return ExemptList::Set(FACE_PROGRAMS.iter().map(|&s| s.to_owned()).collect());
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "0" {
        return ExemptList::Set(std::collections::HashSet::new());
    }
    if trimmed.eq_ignore_ascii_case("all") {
        return ExemptList::All;
    }
    let mut set = std::collections::HashSet::new();
    for entry in trimmed.split(',') {
        let token = entry.trim().to_ascii_lowercase();
        if token.len() == 16 && token.bytes().all(|b| b.is_ascii_hexdigit()) {
            set.insert(token);
        }
    }
    ExemptList::Set(set)
}

/// `VICTORY_LDS_BOUNDS` (default on; `=0` off): clamp LDS dword indices to the
/// shader's declared shared memory so out-of-bounds reads yield 0 and out-of-bounds
/// writes/atomics are dropped without clobbering host scratch slots.
fn lds_bounds_on() -> bool {
    #[cfg(test)]
    if let Some(on) = lower_lds_tests::TEST_LDS_BOUNDS.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LDS_BOUNDS").is_none_or(|v| v != "0"))
}

/// `VICTORY_LDS_MESH_FREE` (default on; `=0` off): permit allocation repair
/// for mesh shaders whose reachable LDS addresses exceed the metadata extent.
/// Never bypass the actual allocated extent or the host's shared-memory limit.
pub fn lds_mesh_free() -> bool {
    #[cfg(test)]
    if let Some(on) = lower_lds_tests::TEST_LDS_MESH_FREE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LDS_MESH_FREE").is_none_or(|v| v != "0"))
}

/// `VICTORY_LDS_BOUNDS_EXEMPT` (default: 25 facial compute shaders; `all`: exempt all;
/// `0` or empty: exempt none; comma-separated 16-hex BLAKE3 hashes: custom set).
fn lds_bounds_exempt() -> bool {
    #[cfg(test)]
    if let Some(on) = lower_lds_tests::TEST_LDS_BOUNDS_EXEMPT.get() {
        return on;
    }
    static LIST: std::sync::OnceLock<ExemptList> = std::sync::OnceLock::new();
    let list = LIST.get_or_init(|| {
        let val = std::env::var("VICTORY_LDS_BOUNDS_EXEMPT").ok();
        parse_exempt_list(val.as_deref())
    });
    match list {
        ExemptList::All => true,
        ExemptList::Set(set) => {
            if set.is_empty() {
                return false;
            }
            PROGRAM.with(|p| {
                let prog = p.borrow();
                !prog.is_empty() && set.contains(prog.as_str())
            })
        }
    }
}

/// Repair an underestimated LDS extent for the existing mesh/face policy only.
/// Infer bounded address expressions before reserving any translator scratch.
/// Unknown addresses still use the runtime bounds check, rather than accessing
/// undefined host memory. The bounds describe unsigned values, not signed ones.
pub(super) fn repaired_title_lds(parts: &super::Parts<'_>, declared: u32, max_dwords: u32) -> u32 {
    let eligible = match parts.native.io {
        StageIo::Ms(_) => lds_mesh_free(),
        StageIo::Cs(_) => lds_bounds_exempt(),
        _ => false,
    };
    if !eligible || declared > max_dwords {
        return declared;
    }

    use std::collections::HashMap;
    let mut bounds = HashMap::<Value, u32>::new();
    if let StageIo::Cs(cs) = parts.native.io {
        for &(v, input) in &parts.io.inputs {
            if let crate::io::Input::ThreadIdInGroup(c) = input {
                if let Some(&n) = cs.threads.get(usize::from(c)) {
                    bounds.insert(v, n.saturating_sub(1));
                }
            }
        }
    }
    let operand_bound = |inst: &Inst, op: &Operand, bounds: &HashMap<Value, u32>| {
        match *op {
            Operand::Literal(n) => Some(n),
            Operand::Const(c) => crate::resource::inline(c),
            Operand::Vector { reg, .. } => bounds.get(&inst.read(Reg::V(reg))?).copied(),
            Operand::Scalar { code, .. } => bounds.get(&inst.read(Reg::S(code))?).copied(),
            _ => None,
        }
    };
    let constant = |op: &Operand| match *op {
        Operand::Literal(n) => Some(n),
        Operand::Const(c) => crate::resource::inline(c),
        _ => None,
    };
    // A limited fixed-point walk handles forward definitions and acyclic
    // joins. A cyclic/unrecognised address stays unknown and is guarded.
    for _ in 0..8 {
        let mut changed = false;
        for block in &parts.p.blocks {
            for phi in &block.phis {
                if bounds.contains_key(&phi.value) {
                    continue;
                }
                let mut hi = 0;
                if !phi.args.is_empty() && phi.args.iter().all(|v| {
                    if let Some(&n) = bounds.get(v) { hi = hi.max(n); true } else { false }
                }) {
                    bounds.insert(phi.value, hi);
                    changed = true;
                }
            }
            for inst in &block.insts {
                let (dst, hi) = match &inst.fields {
                    Fields::Valu(op) if op.sdwa.is_none() && op.dpp.is_none()
                        && op.neg == 0 && op.abs == 0 && op.omod == 0 && !op.clamp => {
                        let at = |i: usize| operand_bound(inst, op.src.get(i)?, &bounds);
                        let k = |i: usize| constant(op.src.get(i)?);
                        let shift = |n: u32, s: u32| u32::try_from(u64::from(n) << (s & 31)).ok();
                        let hi = (|| match inst.name() {
                            "v_mov_b32" => at(0),
                            "v_add_nc_u32" | "v_add_co_u32" => at(0)?.checked_add(at(1)?),
                            "v_mul_lo_u32" => at(0)?.checked_mul(at(1)?),
                            "v_lshlrev_b32" => shift(at(1)?, k(0)?),
                            "v_lshrrev_b32" => Some(at(1)? >> (k(0)? & 31)),
                            "v_lshl_add_u32" => shift(at(0)?, k(1)?)?.checked_add(at(2)?),
                            "v_and_b32" => match (at(0), at(1)) {
                                (Some(a), Some(b)) => Some(a.min(b)),
                                (a, b) => a.or(b),
                            },
                            _ => None,
                        })();
                        (op.dst.as_ref(), hi)
                    }
                    Fields::Sop { dst, src, imm } => {
                        let hi = match inst.name() {
                            "s_mov_b32" => src.first().and_then(|op| operand_bound(inst, op, &bounds)),
                            "s_movk_i32" => imm.map(|n| (n as i16 as i32) as u32),
                            _ => None,
                        };
                        (dst.as_ref(), hi)
                    }
                    _ => (None, None),
                };
                let (Some(dst), Some(hi)) = (dst, hi) else { continue; };
                let reg = match *dst {
                    Operand::Vector { reg, dwords: 1 } => Reg::V(reg),
                    Operand::Scalar { code, dwords: 1 } => Reg::S(code),
                    _ => continue,
                };
                // A predicated write may retain an older VGPR value. The
                // inferred extent is only an allocation hint, never a proof
                // that later dynamic accesses can omit the runtime guard.
                if let Some(v) = inst.write(reg) {
                    if let std::collections::hash_map::Entry::Vacant(e) = bounds.entry(v) {
                        e.insert(hi);
                        changed = true;
                    }
                }
            }
        }
        if !changed { break; }
    }

    let mut required = declared;
    let mut unresolved = 0u32;
    let mut beyond_host = 0u32;
    for inst in parts.p.blocks.iter().flat_map(|b| &b.insts) {
        let Fields::Ds { addr: Some(addr), offset0, offset1, gds: false, .. } = &inst.fields
            else { continue; };
        let name = inst.name();
        if name.contains("permute") || name.starts_with("ds_swizzle") {
            continue;
        }
        let Some(base) = operand_bound(inst, addr, &bounds) else {
            unresolved += 1;
            continue;
        };
        let width = match name.rsplit('_').next() {
            Some("b64") => 2, Some("b96") => 3, Some("b128") => 4, _ => 1,
        };
        let offset = if name.starts_with("ds_read2") || name.starts_with("ds_write2") {
            u32::from((*offset0).max(*offset1)) * width * 4 *
                if name.contains("st64") { 64 } else { 1 }
        } else {
            u32::from(*offset0) | (u32::from(*offset1) << 8)
        };
        let Some(last) = base.checked_add(offset).and_then(|n| n.checked_add(4 * (width - 1))) else {
            beyond_host += 1;
            continue;
        };
        let end = (last >> 2) + 1;
        if end <= max_dwords {
            required = required.max(end);
        } else {
            beyond_host += 1;
        }
    }
    if std::env::var_os("VICTORY_LDS_ALLOC_WHY").is_some_and(|v| v != "0") {
        eprintln!("LDS-ALLOC {} {:?} declared={} required={} max={} unresolved={} beyond_host={}",
            current_program(), parts.native.stage, declared * 4, required * 4,
            max_dwords * 4, unresolved, beyond_host);
    }
    required
}

/// `VICTORY_LDS_FIRST_INIT` (default on; `=0` off): execute thread-0 constant
/// LDS initialization unconditionally so workgroups where thread 0 exited early
/// never read uninitialized groupshared memory on host GPUs.
fn lds_first_init_on() -> bool {
    #[cfg(test)]
    if let Some(on) = lower_lds_tests::TEST_LDS_FIRST_INIT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LDS_FIRST_INIT").is_none_or(|v| v != "0"))
}

impl<'a> Lower<'a> {
    fn lane_bit_of(&mut self, at: usize, lane: V, lo: V, hi: V) -> V {
        let (k31, k32, one, z) = (
            self.s.m.i32(31),
            self.s.m.i32(32),
            self.s.m.i32(1),
            self.s.m.i32(0),
        );
        let low = self.s.m.cmp(at, pred::IULT, lane, k32);
        let word = self.s.m.select(at, low, lo, hi);
        let sh = self.s.m.bin(at, Bin::And, lane, k31);
        let t = self.s.m.bin(at, Bin::LShr, word, sh);
        let t = self.s.m.bin(at, Bin::And, t, one);
        self.s.m.cmp(at, pred::NE, t, z)
    }

    /// Whether `src` is active under the current `EXEC` mask (`guard` for
    /// straight-line narrowing, plus the host wave's live lanes for branch
    /// structurization). On pixel quad ops with no guard, returns `None` so
    /// WQM helper lanes remain readable (`waveActiveBallot` excludes helpers).
    fn src_lane_active(
        &mut self,
        src: V,
        guard: Option<V>,
        mesh_quad: bool,
        quad_lanes: Option<[u8; 4]>,
    ) -> Option<V> {
        let c = self.cur;
        if self.s.pixel {
            let g = guard?;
            let (one, zero) = (self.s.m.i32(1), self.s.m.i32(0));
            let active_i32 = self.s.m.select(c, g, one, zero);
            let picked = match quad_lanes {
                Some(lanes) => self.quad_read(active_i32, lanes),
                None => self.quad_pick(active_i32, src),
            };
            return Some(self.s.m.cmp(c, pred::NE, picked, zero));
        }
        let bit = guard.unwrap_or_else(|| self.s.m.bool(true));
        let i32t = self.s.t.i32;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let ballot = self
            .s
            .op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit]);
        self.s.flags |= flags::WAVE_OPS;
        let (lo, hi) = (
            self.s.m.extract(c, ballot, 0),
            self.s.m.extract(c, ballot, 1),
        );
        let ballot_lane = if mesh_quad {
            let host_lane = self
                .s
                .op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
            let (not3, three) = (self.s.m.i32(!3), self.s.m.i32(3));
            let base = self.s.m.bin(c, Bin::And, host_lane, not3);
            let q = self.s.m.bin(c, Bin::And, src, three);
            self.s.m.bin(c, Bin::Or, base, q)
        } else {
            src
        };
        Some(self.lane_bit_of(c, ballot_lane, lo, hi))
    }

    /// LDS (thread-group shared memory) and `ds_swizzle`.
    pub(super) fn ds(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Ds {
            dst,
            addr,
            data,
            offset0,
            offset1,
            gds,
        } = &inst.fields
        else {
            unreachable!()
        };
        if *gds {
            return Err("GDS");
        }
        let name = inst.name();
        // (a shuffle reads other lanes: it is not memory)
        let guard = if name == "ds_swizzle_b32" || name.contains("permute") {
            self.guard(b, i)?
        } else {
            self.memory_guard(b, i)?
        };
        let c = self.cur;
        let offset = u32::from(*offset0) | u32::from(*offset1) << 8;
        let dst_reg = match dst {
            Some(Operand::Vector { reg, .. }) => Some(*reg),
            _ => None,
        };
        if name == "ds_swizzle_b32" {
            // Bit 15 set: each lane of a quad picks a lane of it; else lanes
            // of each group of 32 combine their index with and/or/xor masks.
            let quad = offset & 0x8000 != 0
                || offset & 0x1C == 0x1C && offset & 0x380 == 0 && offset >> 10 & 0x1F < 4;
            // Mesh: host quads are threads 4n..4n+3 of a 1D group, as the
            // console's, so quad-local swizzles read through quad operations.
            let mesh_quad = self.s.mesh.is_some() && quad;
            if !mesh_quad {
                self.cross_lane(quad)?;
            }
            // The source sits in the address field.
            let x = self.vgprs(inst, addr.as_ref().ok_or("a swizzle source")?, 1)?[0];
            let lane = self.lane_index();
            let k = |l: &mut Self, v: u32| l.s.m.i32(v);
            let src = if offset & 0x8000 != 0 {
                let (three, one) = (k(self, 3), k(self, 1));
                let sel = self.s.m.bin(c, Bin::And, lane, three);
                let sh = self.s.m.bin(c, Bin::Shl, sel, one);
                let pattern = k(self, offset & 0xFF);
                let pick = self.s.m.bin(c, Bin::LShr, pattern, sh);
                let pick = self.s.m.bin(c, Bin::And, pick, three);
                let not3 = k(self, !3);
                let base = self.s.m.bin(c, Bin::And, lane, not3);
                self.s.m.bin(c, Bin::Or, base, pick)
            } else {
                let and = k(self, offset & 0x1F | !0x1F);
                let or = k(self, offset >> 5 & 0x1F);
                let xor = k(self, offset >> 10 & 0x1F);
                let t = self.s.m.bin(c, Bin::And, lane, and);
                let t = self.s.m.bin(c, Bin::Or, t, or);
                self.s.m.bin(c, Bin::Xor, t, xor)
            };
            let quad_lanes = self.helpers_read(quad).then(|| {
                if offset & 0x8000 != 0 {
                    [0, 1, 2, 3].map(|i| (offset >> (2 * i) & 3) as u8)
                } else {
                    [0, 1, 2, 3].map(|i| ((i & offset | offset >> 5 & 3) ^ offset >> 10 & 3) as u8 & 3)
                }
            });
            let src_ok = self.src_lane_active(src, guard, mesh_quad, quad_lanes);
            let mut r = if mesh_quad {
                self.quad_pick(x, src)
            } else if let Some(lanes) = quad_lanes {
                self.quad_read(x, lanes)
            } else {
                // WaveReadLaneAt requires an active source lane on NVIDIA even when
                // its result is masked off afterwards.
                let safe_src = match src_ok {
                    Some(ok) => self.s.m.select(c, ok, src, lane),
                    None => src,
                };
                self.read_lane(x, safe_src)
            };
            if let Some(ok) = src_ok {
                let zero = k(self, 0);
                r = self.s.m.select(c, ok, r, zero);
            }
            let reg = dst_reg.ok_or("a swizzle result")?;
            self.write(inst, Reg::V(reg), r, guard);
            return Ok(());
        }
        if name == "ds_bpermute_b32" {
            // RDNA2 ISA section 10.4.4: backward permute gathers within the caller's
            // 32-lane half (`local = ((addr + offset) >> 2) & 31`), so wave64 programs
            // running on two 32-lane host waves stay inside their own host wave. An
            // inactive source lane yields 0 instead of undefined host register data.
            self.cross_lane(false)?;
            let at = self.vgprs(inst, addr.as_ref().ok_or("a permute address")?, 1)?[0];
            let x = self.vgprs(inst, data.first().ok_or("a permute source")?, 1)?[0];
            let o = self.s.m.i32(offset);
            let at = self.s.m.bin(c, Bin::Add, at, o);
            let two = self.s.m.i32(2);
            let src = self.s.m.bin(c, Bin::LShr, at, two);
            let mask = self.s.m.i32(31);
            let local = self.s.m.bin(c, Bin::And, src, mask);
            let lane = self.lane_index();
            let zero = self.s.m.i32(0);
            let live = guard.unwrap_or_else(|| self.s.m.bool(true));
            let four = self.s.m.named_struct("dx.types.fouri32", vec![self.s.t.i32; 4]);
            let ballot = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[live]);
            self.s.flags |= flags::WAVE_OPS;
            let low = self.s.m.extract(c, ballot, 0);
            let (source, active) = if self.s.wave_size == Some(64) {
                let half_bit = self.s.m.i32(32);
                let half = self.s.m.bin(c, Bin::And, lane, half_bit);
                let upper = self.s.m.cmp(c, pred::NE, half, zero);
                let high = self.s.m.extract(c, ballot, 1);
                (
                    self.s.m.bin(c, Bin::Or, local, half),
                    self.s.m.select(c, upper, high, low),
                )
            } else {
                (local, low)
            };
            let one = self.s.m.i32(1);
            let bit = self.s.m.bin(c, Bin::Shl, one, local);
            let selected = self.s.m.bin(c, Bin::And, active, bit);
            let active = self.s.m.cmp(c, pred::NE, selected, zero);
            // WaveReadLaneAt requires an active source even when its result is discarded.
            let safe_source = self.s.m.select(c, active, source, lane);
            let value = self.read_lane(x, safe_source);
            let r = self.s.m.select(c, active, value, zero);
            let reg = dst_reg.ok_or("a permute result")?;
            self.write(inst, Reg::V(reg), r, guard);
            return Ok(());
        }
        if self.s.title_lds_dwords == 0 {
            return Err("LDS the program does not allocate");
        }
        let mut a = self.vgprs(inst, addr.as_ref().ok_or("an LDS address")?, 1)?[0];
        if let Some(zero_dep) = self.lds_warp_sync_zero {
            a = self.s.m.bin(self.cur, Bin::Or, a, zero_dep);
        }
        let limit = if lds_bounds_on() && self.s.title_lds_dwords > 0 {
            // Exempt programs may extend their title allocation before lowering,
            // but must still respect it (scratch follows this exact boundary).
            // CLAMPED counts the legacy strict-metadata policy, not this guard.
            if !lds_bounds_exempt() && !(self.s.mesh.is_some() && lds_mesh_free()) {
                CLAMPED.set(CLAMPED.get() + 1);
                CLAMPED_MESH.set(self.s.mesh.is_some());
            }
            self.s.title_lds_dwords
        } else {
            0
        };
        let dword = |l: &mut Self, bytes: u32| -> (V, Option<V>) {
            let c = l.cur;
            let o = l.s.m.i32(bytes);
            let at = l.s.m.bin(c, Bin::Add, a, o);
            let two = l.s.m.i32(2);
            let index = l.s.m.bin(c, Bin::LShr, at, two);
            let lds = l.s.lds();
            if limit == 0 {
                return (l.s.m.element(c, lds, index), None);
            }
            if let Some(idx_k) = l.s.m.int_value(index)
                && (idx_k as u32) < limit
            {
                return (l.s.m.element(c, lds, index), None);
            }
            let end = l.s.m.i32(limit);
            let inside = l.s.m.cmp(c, pred::IULT, index, end);
            let last = l.s.m.i32(limit - 1);
            let safe = l.s.m.select(c, inside, index, last);
            (l.s.m.element(c, lds, safe), Some(inside))
        };
        let combine_guard = |l: &mut Self, g: Option<V>, inside: Option<V>| -> Option<V> {
            match (g, inside) {
                (Some(a), Some(b)) => Some(l.s.m.bin(l.cur, Bin::And, a, b)),
                (g, None) => g,
                (None, i) => i,
            }
        };
        let read_bounded = |l: &mut Self, val: V, inside: Option<V>| -> V {
            match inside {
                Some(in_b) => {
                    let zero = l.s.m.i32(0);
                    l.s.m.select(l.cur, in_b, val, zero)
                }
                None => val,
            }
        };
        let width = |n: &str| match n.rsplit('_').next() {
            Some("b64") => 2,
            Some("b96") => 3,
            Some("b128") => 4,
            _ => 1,
        };
        // (byte offset, dwords) per element; read2/write2 scale their two
        // offsets by the element size (×64 for st64).
        let pair = |n: &str| -> Vec<(u32, u32)> {
            let w = width(n);
            let scale = 4 * w * if n.contains("st64") { 64 } else { 1 };
            vec![
                (u32::from(*offset0) * scale, w),
                (u32::from(*offset1) * scale, w),
            ]
        };
        // Bytes and halves: the dword holding them, and their bit position
        // in it (naturally aligned, so they never straddle dwords).
        // `_d16` reads fill a register's low half (`_d16_hi` its high half)
        // and keep the other; `_d16_hi` writes take the data's high half.
        let base = name.trim_end_matches("_hi").trim_end_matches("_d16");
        let sub = match base {
            "ds_read_u8" | "ds_read_i8" | "ds_write_b8" => Some(8u32),
            "ds_read_u16" | "ds_read_i16" | "ds_write_b16" => Some(16),
            _ => None,
        };
        let sub = sub.filter(|_| {
            base == name
                || name.ends_with("_d16") && base.starts_with("ds_read")
                || name.ends_with("_d16_hi")
        });
        if let Some(bits) = sub {
            let (p, inside) = dword(self, offset);
            let o = self.s.m.i32(offset);
            let at = self.s.m.bin(c, Bin::Add, a, o);
            let three = self.s.m.i32(3);
            let byte = self.s.m.bin(c, Bin::And, at, three);
            let sh = self.s.m.bin(c, Bin::Shl, byte, three);
            let mask = self.s.m.i32((1u32 << bits) - 1);
            if name.starts_with("ds_read") {
                let reg = dst_reg.ok_or("an LDS read result")?;
                let w = self.s.m.load(c, p);
                let x = self.s.m.bin(c, Bin::LShr, w, sh);
                let x = if base.contains("_i") {
                    let k = self.s.m.i32(32 - bits);
                    let x = self.s.m.bin(c, Bin::Shl, x, k);
                    self.s.m.bin(c, Bin::AShr, x, k)
                } else {
                    self.s.m.bin(c, Bin::And, x, mask)
                };
                let x = read_bounded(self, x, inside);
                let x = if base == name {
                    x
                } else {
                    let old = match inst.read(Reg::V(reg)) {
                        Some(v) => self.i32_of(v)?,
                        None => self.s.m.i32(0),
                    };
                    let half = self.s.m.i32(0xFFFF);
                    let x = self.s.m.bin(c, Bin::And, x, half);
                    let (x, keep) = if name.ends_with("_hi") {
                        let k16 = self.s.m.i32(16);
                        (self.s.m.bin(c, Bin::Shl, x, k16), half)
                    } else {
                        (x, self.s.m.i32(0xFFFF_0000))
                    };
                    let old = self.s.m.bin(c, Bin::And, old, keep);
                    self.s.m.bin(c, Bin::Or, old, x)
                };
                self.write(inst, Reg::V(reg), x, guard);
            } else {
                // Clear, then set: two atomics, so lanes writing other
                // bytes of the dword keep theirs.
                let mut x = self.vgprs(inst, data.first().ok_or("an LDS write")?, 1)?[0];
                if name != base {
                    // The data's high half.
                    let k16 = self.s.m.i32(16);
                    x = self.s.m.bin(c, Bin::LShr, x, k16);
                }
                let x = self.s.m.bin(c, Bin::And, x, mask);
                let x = self.s.m.bin(c, Bin::Shl, x, sh);
                let m = self.s.m.bin(c, Bin::Shl, mask, sh);
                let ones = self.s.m.i32(u32::MAX);
                let keep = self.s.m.bin(c, Bin::Xor, m, ones);
                use crate::emit::bitcode::Rmw;
                let eff_guard = combine_guard(self, guard, inside);
                let at = self.begin_guarded(eff_guard);
                self.s.m.atomic(self.cur, Rmw::And, p, keep);
                self.s.m.atomic(self.cur, Rmw::Or, p, x);
                self.end_guarded(at, &[]);
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("ds_read") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return Err("an LDS read of bytes or halves");
            };
            let reg = dst_reg.ok_or("an LDS read result")?;
            let mut n = 0;
            for (off, w) in elements {
                for k in 0..w {
                    let (p, inside) = dword(self, off + 4 * k);
                    let x = self.s.m.load(self.cur, p);
                    let x = read_bounded(self, x, inside);
                    self.write(inst, Reg::V(reg + n), x, guard);
                    n += 1;
                }
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("ds_write") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return Err("an LDS write of bytes or halves");
            };
            if let Some((first_tid, const_stores)) =
                self.detect_first_thread_lds_init(b, i, addr.as_ref(), data, &elements)
            {
                let at = self.begin_guarded(Some(first_tid));
                let lds = self.s.lds();
                for (dw_idx, val_const) in const_stores {
                    let mut idx_v = self.s.m.i32(dw_idx);
                    if let Some(zero_dep) = self.lds_warp_sync_zero {
                        idx_v = self.s.m.bin(self.cur, Bin::Or, idx_v, zero_dep);
                    }
                    let p = self.s.m.element(self.cur, lds, idx_v);
                    let val_v = self.s.m.i32(val_const);
                    self.s.m.store(self.cur, p, val_v);
                }
                self.end_guarded(at, &[]);
                return Ok(());
            }
            let mut stores = Vec::new();
            for (e, (off, w)) in elements.into_iter().enumerate() {
                let vals = self.vgprs(inst, data.get(e).ok_or("an LDS write")?, w as u8)?;
                for (k, x) in vals.into_iter().enumerate() {
                    stores.push((off + 4 * k as u32, x));
                }
            }
            let at = self.begin_guarded(guard);
            for (off, x) in stores {
                let (p, inside) = dword(self, off);
                let inner = self.begin_guarded(inside);
                self.s.m.store(self.cur, p, x);
                self.end_guarded(inner, &[]);
            }
            self.end_guarded(at, &[]);
            return Ok(());
        }
        // Atomics: the old value returns with `_rtn`.
        let op = name
            .strip_prefix("ds_")
            .map(|n| n.replace("_rtn", ""))
            .ok_or("an LDS operation")?;
        use crate::emit::bitcode::Rmw;
        let rmw = match op.as_str() {
            "add_u32" => Some(Rmw::Add),
            "sub_u32" => Some(Rmw::Sub),
            "and_b32" => Some(Rmw::And),
            "or_b32" => Some(Rmw::Or),
            "xor_b32" => Some(Rmw::Xor),
            "min_i32" => Some(Rmw::Min),
            "max_i32" => Some(Rmw::Max),
            "min_u32" => Some(Rmw::UMin),
            "max_u32" => Some(Rmw::UMax),
            "wrxchg_b32" => Some(Rmw::Xchg),
            "cmpst_b32" | "max_f32" | "min_f32" => None,
            _ => return Err("an LDS operation"),
        };
        let v0 = self.vgprs(inst, data.first().ok_or("an LDS atomic")?, 1)?[0];
        let v1 = match data.get(1) {
            Some(d) => Some(self.vgprs(inst, d, 1)?[0]),
            None => None,
        };
        let old_reg = dst_reg.and_then(|r| inst.read(Reg::V(r)).map(|v| (r, v)));
        let outside = match old_reg {
            Some((_, v)) => self.i32_of(v).unwrap_or(self.s.m.i32(0)),
            None => self.s.m.i32(0),
        };
        let (p, inside) = dword(self, offset);
        let eff_guard = combine_guard(self, guard, inside);
        let fallback = match inside {
            Some(in_b) => {
                let zero = self.s.m.i32(0);
                self.s.m.select(self.cur, in_b, outside, zero)
            }
            None => outside,
        };
        if let Some(max) = match op.as_str() {
            "max_f32" => Some(true),
            "min_f32" => Some(false),
            _ => None,
        } {
            let at = self.begin_guarded(eff_guard);
            let r = self.lds_float_min_max(p, v0, max);
            let r = self.end_guarded(at, &[(r, fallback)])[0];
            if let Some(reg) = dst_reg {
                self.write(inst, Reg::V(reg), r, None);
            }
            return Ok(());
        }
        let at = self.begin_guarded(eff_guard);
        // A subtraction of a value that is no constant, as `ds_add` of its negation (HLSL's
        // `InterlockedAdd(shared, -x)`) or as `ds_sub`, is a compare-exchange loop: NVIDIA's
        // compiler refuses `atomicrmw add` of `0 - x` and `atomicrmw sub` on group-shared
        // memory, the whole pipeline failing with E_OUTOFMEMORY.
        let take = match rmw {
            Some(Rmw::Add) => self.s.m.negation_of(v0),
            Some(Rmw::Sub) if !matches!(v0, V::Const(_)) => Some(v0),
            _ => None,
        };
        let r = match rmw {
            _ if let Some(x) = take => self.lds_rmw_loop(p, |l, old| l.s.m.bin(l.cur, Bin::Sub, old, x)),
            Some(op) => self.s.m.atomic(self.cur, op, p, v0),
            // Compare with data0, store data1.
            None => self
                .s
                .m
                .cmpxchg(self.cur, p, v0, v1.ok_or("an LDS compare")?),
        };
        let r = self.end_guarded(at, &[(r, fallback)])[0];
        if let Some(reg) = dst_reg {
            self.write(inst, Reg::V(reg), r, None);
        }
        Ok(())
    }

    /// Detects a compute workgroup's thread-0 constant LDS initialization guarded
    /// by `v_cmpx_eq_u32 exec, 0, <tid>` where `<tid>` is an entry thread-id-in-group
    /// component (or bitwise OR of components). Returns `(is_first_thread, [(dword_index, value)])`
    /// so thread 0 executes the initialization even if its lane was masked off earlier.
    fn detect_first_thread_lds_init(
        &mut self,
        b: usize,
        i: usize,
        addr: Option<&Operand>,
        data: &[Operand],
        elements: &[(u32, u32)],
    ) -> Option<(V, Vec<(u32, u32)>)> {
        if !lds_first_init_on() || self.s.title_lds_dwords == 0 {
            return None;
        }
        let StageIo::Cs(_) = self.x.native.io else {
            return None;
        };

        let p = self.x.p;
        let insts = &p.blocks[b].insts;
        let inst = &insts[i];
        let resolve_const = |mut v: Value| -> Option<u32> {
            for _ in 0..8 {
                let def = p
                    .blocks
                    .iter()
                    .flat_map(|blk| &blk.insts)
                    .find(|k| k.writes.iter().any(|w| w.1 == v))?;
                match (def.name(), &def.fields) {
                    ("v_mov_b32", Fields::Valu(op)) if op.sdwa.is_none() && op.dpp.is_none() => {
                        match op.src.first()? {
                            &Operand::Literal(k) => return Some(k),
                            &Operand::Const(c) => return crate::resource::inline(c),
                            &Operand::Vector { reg, .. } => v = def.read(Reg::V(reg))?,
                            &Operand::Scalar { code, .. } => v = def.read(Reg::S(code))?,
                            _ => return None,
                        }
                    }
                    ("s_mov_b32", Fields::Sop { src, .. }) => match src.first()? {
                        &Operand::Literal(k) => return Some(k),
                        &Operand::Const(c) => return crate::resource::inline(c),
                        &Operand::Scalar { code, .. } => v = def.read(Reg::S(code))?,
                        _ => return None,
                    },
                    ("s_movk_i32", Fields::Sop { imm: Some(k), .. }) => {
                        return Some((*k as i16) as i32 as u32);
                    }
                    _ => return None,
                }
            }
            None
        };

        let &Operand::Vector { reg: addr_reg, .. } = addr? else {
            return None;
        };
        let base_addr = resolve_const(inst.read(Reg::V(addr_reg))?)?;

        let mut const_stores = Vec::new();
        for (e, &(off, w)) in elements.iter().enumerate() {
            let &Operand::Vector { reg: data_reg, .. } = data.get(e)? else {
                return None;
            };
            for k in 0..w {
                let val_k = resolve_const(inst.read(Reg::V(data_reg + k as u8))?)?;
                let byte_addr = base_addr.checked_add(off + 4 * k)?;
                let dw_idx = byte_addr >> 2;
                if dw_idx >= self.s.title_lds_dwords {
                    return None;
                }
                const_stores.push((dw_idx, val_k));
            }
        }

        let j = (0..i)
            .rev()
            .find(|&k| insts[k].write(Reg::S(EXEC)).is_some())?;
        if insts[j + 1..i].iter().any(|k| k.name() == "s_barrier") {
            return None;
        }
        let Fields::Valu(cmp) = &insts[j].fields else {
            return None;
        };
        if insts[j].name() != "v_cmpx_eq_u32" || cmp.sdwa.is_some() || cmp.dpp.is_some() {
            return None;
        }
        let tid_val = match cmp.src.as_slice() {
            [Operand::Const(128), Operand::Vector { reg, .. }]
            | [Operand::Vector { reg, .. }, Operand::Const(128)] => {
                insts[j].read(Reg::V(*reg))?
            }
            _ => return None,
        };

        let entry_tid_component = |v: Value| -> Option<u8> {
            p.inputs.iter().find(|entry| entry.1 == v).and_then(|entry| match entry.0 {
                Reg::V(c @ 0..=2) => Some(c),
                _ => None,
            })
        };

        let mut dim_values: [Option<Value>; 3] = [None; 3];
        let mut work = vec![tid_val];
        let mut steps = 0usize;
        while let Some(v) = work.pop() {
            steps += 1;
            if steps > 16 {
                return None;
            }
            if let Some(dim) = entry_tid_component(v) {
                dim_values[usize::from(dim)] = Some(v);
                continue;
            }
            let def = p
                .blocks
                .iter()
                .flat_map(|blk| &blk.insts)
                .find(|k| k.writes.iter().any(|w| w.1 == v))?;
            let Fields::Valu(op) = &def.fields else {
                return None;
            };
            if def.name() != "v_or_b32" || op.sdwa.is_some() || op.dpp.is_some() {
                return None;
            }
            for src_op in &op.src {
                let Operand::Vector { reg, .. } = *src_op else {
                    return None;
                };
                work.push(def.read(Reg::V(reg))?);
            }
        }
        if !dim_values.iter().any(|v| v.is_some()) {
            return None;
        }

        let c = self.cur;
        let mut combined: Option<V> = None;
        for entry_val in dim_values.into_iter().flatten() {
            let comp = self.i32_of(entry_val).ok()?;
            combined = Some(match combined {
                None => comp,
                Some(prev) => self.s.m.bin(c, Bin::Or, prev, comp),
            });
        }
        let tid_bits = combined?;
        let zero = self.s.m.i32(0);
        let is_zero = self.s.m.cmp(c, pred::EQ, tid_bits, zero);
        Some((is_zero, const_stores))
    }

    /// `ds_max_f32` (`max`) or `ds_min_f32` on the LDS dword at `p` with
    /// the float bits `data`; the old bits return.
    ///
    /// DXIL has no float atomics on group-shared memory, so this is a
    /// compare-exchange loop around [`Lower::lds_float_pick`], which gives
    /// what RDNA2 writes (measured on gfx1036, reported on the pull
    /// request): an sNaN, data first, then memory, is written quieted;
    /// otherwise a NaN loses to a number (two quiet NaNs give the data);
    /// numbers compare as floats with -0 below +0.
    // shortcut: f32 denormals compare as kept; with the console's MODE
    // flushing them they would order as ±0 first (MODE is not modelled).
    fn lds_float_min_max(&mut self, p: V, data: V, max: bool) -> V {
        self.lds_rmw_loop(p, |l, old| l.lds_float_pick(old, data, max))
    }

    /// A read-modify-write of the LDS dword at `p` as a compare-exchange loop: `new` gives,
    /// in the loop's one block, what is written over the old value; the old value returns.
    fn lds_rmw_loop(&mut self, p: V, new: impl FnOnce(&mut Self, V) -> V) -> V {
        let pre = self.cur;
        let init = self.s.m.load(pre, p);
        let (lp, exit) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(pre, Term::Br(lp));
        let i32t = self.s.t.i32;
        let old = self.s.m.phi(lp, i32t);
        self.cur = lp;
        let new = new(self, old);
        let prev = self.s.m.cmpxchg(lp, p, old, new);
        let done = self.s.m.cmp(lp, pred::EQ, prev, old);
        self.s.m.set_phi(old, vec![(init, pre), (prev, lp)]);
        self.s.m.terminate(lp, Term::CondBr(done, exit, lp));
        self.cur = exit;
        old
    }

    /// What `ds_max_f32` (`max`) or `ds_min_f32` writes over the dword
    /// `mem` with `data` (float bits; see [`Lower::lds_float_min_max`]).
    fn lds_float_pick(&mut self, mem: V, data: V, max: bool) -> V {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (abs_mask, inf, quiet, zero) = (
            k(self, 0x7FFF_FFFF),
            k(self, 0x7F80_0000),
            k(self, 0x40_0000),
            k(self, 0),
        );
        let nan = |l: &mut Self, x: V| {
            let m = l.s.m.bin(c, Bin::And, x, abs_mask);
            l.s.m.cmp(c, pred::IUGT, m, inf)
        };
        let snan = |l: &mut Self, x: V| {
            let n = nan(l, x);
            let q = l.s.m.bin(c, Bin::And, x, quiet);
            let sig = l.s.m.cmp(c, pred::EQ, q, zero);
            l.s.m.bin(c, Bin::And, n, sig)
        };
        // A total order of the numbers as signed integers, -0 below +0:
        // negative floats' magnitude bits reversed.
        let key = |l: &mut Self, x: V| {
            let k31 = l.s.m.i32(31);
            let sign = l.s.m.bin(c, Bin::AShr, x, k31);
            let flip = l.s.m.bin(c, Bin::And, sign, abs_mask);
            l.s.m.bin(c, Bin::Xor, x, flip)
        };
        let (dk, mk) = (key(self, data), key(self, mem));
        let take = self
            .s
            .m
            .cmp(c, if max { pred::SGT } else { pred::SLT }, dk, mk);
        let r = self.s.m.select(c, take, data, mem);
        let (dn, mn) = (nan(self, data), nan(self, mem));
        // One NaN: the number; two quiet NaNs: the data.
        let r = self.s.m.select(c, mn, data, r);
        let both = self.s.m.bin(c, Bin::And, dn, mn);
        let only_data = {
            let t = self.s.m.bool(true);
            let not_both = self.s.m.bin(c, Bin::Xor, both, t);
            self.s.m.bin(c, Bin::And, dn, not_both)
        };
        let r = self.s.m.select(c, only_data, mem, r);
        // Signalling NaNs win, quieted: the data's first.
        let qm = self.s.m.bin(c, Bin::Or, mem, quiet);
        let sm = snan(self, mem);
        let r = self.s.m.select(c, sm, qm, r);
        let qd = self.s.m.bin(c, Bin::Or, data, quiet);
        let sd = snan(self, data);
        self.s.m.select(c, sd, qd, r)
    }

}

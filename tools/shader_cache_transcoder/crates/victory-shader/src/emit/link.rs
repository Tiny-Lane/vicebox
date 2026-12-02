//! Pipeline-level linking for mesh shaders whose standalone outputs exceed
//! D3D12's 32 KiB limit ([`link_mesh`], [`link_mesh_depth_only`]).
//!
//! DXIL validation enforces:
//!   `4 * (vertex_scalars * align32(max_vertices) + prim_scalars * align32(max_primitives)) <= 32768`
//! counting 4 bytes per declared component even when the console stage used
//! packed 16-bit outputs. For a 128-vertex mesh shader, more than 64 live
//! vertex scalars cannot validate standalone without unsafe vertex-count
//! clamping or dropping outputs some pixel shader still reads.
//!
//! Because D3D12 links mesh and pixel stages by semantic, re-translating a
//! pipeline's MS+PS pair together lets the mesh stage declare and store only
//! its system values plus the arbitrary outputs that pixel shader actually
//! reads, while the pixel shader drops any unread arbitrary inputs so linkage
//! stays exact. Retained elements keep their original rows, columns, and
//! interpolation modes, and root bindings are verified to remain identical.

use super::container::{MESH_OUTPUT_LIMIT, SigElement, mesh_output_bytes};
use super::{HostShader, translate};
use crate::ShaderError;
use crate::dxbc::{Container, FourCC, u32_at};
use crate::native::HwStage;

thread_local! {
    /// Active pipeline-link omission lists for the current thread ([`with_linked`]).
    static LINKED: std::cell::RefCell<Option<Linked>> = const { std::cell::RefCell::new(None) };
}

/// Arbitrary-semantic elements omitted from a stage's signatures when lowered
/// for a specific linked pipeline, matched case-insensitively by (name, index).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct Linked {
    pub inputs: Vec<(String, u32)>,
    pub outputs: Vec<(String, u32)>,
    pub prims: Vec<(String, u32)>,
}

struct LinkedGuard(Option<Linked>);

impl Drop for LinkedGuard {
    fn drop(&mut self) {
        LINKED.set(self.0.take());
    }
}

/// Runs `f` with linked-pipeline signature omissions active on this thread.
///
/// Omitted outputs are neither declared nor stored; kept elements preserve
/// their original rows, columns, and interpolation modes while compacting DXIL
/// signature IDs. Omitting an input that the program actually reads fails
/// lowering so live data is never dropped silently.
pub(super) fn with_linked<R>(linked: Linked, f: impl FnOnce() -> R) -> R {
    let _guard = LinkedGuard(LINKED.replace(Some(linked)));
    f()
}

/// Per-element omission flags for `inputs`, `outputs`, and `prims` (empty
/// vectors when not running inside [`with_linked`]). Only arbitrary semantics
/// (`kind == 0`) may be omitted; system values are always retained.
pub(super) fn left_out(
    inputs: &[SigElement],
    outputs: &[SigElement],
    prims: &[SigElement],
) -> (Vec<bool>, Vec<bool>, Vec<bool>) {
    LINKED.with_borrow(|l| match l {
        Some(l) => {
            let mark = |els: &[SigElement], names: &[(String, u32)]| -> Vec<bool> {
                if names.is_empty() {
                    return Vec::new();
                }
                els.iter()
                    .map(|e| {
                        e.kind == 0
                            && names
                                .iter()
                                .any(|(n, i)| n.eq_ignore_ascii_case(&e.name) && *i == e.index)
                    })
                    .collect()
            };
            (
                mark(inputs, &l.inputs),
                mark(outputs, &l.outputs),
                mark(prims, &l.prims),
            )
        }
        None => (Vec::new(), Vec::new(), Vec::new()),
    })
}

/// Returns the DXIL-validated mesh output size in bytes for a mesh shader
/// container, or `None` for non-mesh stages.
pub fn mesh_output_size(dxil: &[u8]) -> Result<Option<u64>, ShaderError> {
    let c = Container::parse(dxil)?;
    let Some(psv) = c.part(FourCC::PSV0) else {
        return Ok(None);
    };
    let info_size = u32_at(psv.data, 0)? as usize;
    let info = psv
        .data
        .get(4..4usize.saturating_add(info_size))
        .ok_or(ShaderError::Malformed("truncated PSV0 runtime info"))?;
    if info.get(24) != Some(&13) {
        return Ok(None);
    }
    let u16_at = |at: usize| -> Result<u32, ShaderError> {
        let bytes = info
            .get(at..at + 2)
            .ok_or(ShaderError::Malformed("truncated mesh PSV0 runtime info"))?;
        Ok(u32::from(u16::from_le_bytes([bytes[0], bytes[1]])))
    };
    let declared = |fourcc| -> Result<Vec<SigElement>, ShaderError> {
        Ok(elements(dxil, fourcc)?
            .into_iter()
            .map(|e| SigElement {
                name: e.name,
                index: e.index,
                kind: 0,
                comp: 0,
                interp: 0,
                row: None,
                col: 0,
                cols: e.mask.count_ones() as u8,
                usage: 0,
                half: false,
            })
            .collect())
    };
    let bytes = mesh_output_bytes(
        &declared(FourCC::OSG1)?,
        &declared(FourCC::PSG1)?,
        u16_at(12)?,
        u16_at(14)?,
    );
    Ok(Some(bytes))
}

/// Returns whether a translated shader fits within D3D12's 32 KiB mesh output
/// limit (always `true` for non-mesh stages).
pub fn mesh_fits(dxil: &[u8]) -> Result<bool, ShaderError> {
    Ok(mesh_output_size(dxil)?.is_none_or(|bytes| bytes <= MESH_OUTPUT_LIMIT))
}

pub(super) fn bindings_match(a: &HostShader, b: &HostShader) -> bool {
    // Compare only the binding contract. Cloning HostShader here copied the
    // entire DXIL twice for every candidate pair, then immediately dropped it.
    // Omitting unread outputs during mesh/pixel linking lets DCE eliminate
    // dead direct-heap and table accesses, so the linked shader's direct_heap
    // and table_access must be subsets of the original's rather than strictly equal.
    let table_access_subset = b.table_access.iter().all(|(&slot, &b_flags)| {
        let a_flags = a.table_access.get(&slot).copied().unwrap_or(0);
        (b_flags & !a_flags) == 0
    });
    a.stage == b.stage
        && a.user_data == b.user_data
        && a.samplers == b.samplers
        && a.static_samplers == b.static_samplers
        && a.root_cbvs == b.root_cbvs
        && a.root_srvs == b.root_srvs
        && a.root_uavs == b.root_uavs
        && a.root_indexed_views == b.root_indexed_views
        && a.half_views == b.half_views
        && (b.direct_heap.to_bits() & !a.direct_heap.to_bits()) == 0
        && table_access_subset
}

/// Standalone DXIL validation does not establish inter-stage linkage.
/// Every live arbitrary PS input must have a matching producer semantic,
/// component type and written components, in either mesh output signature.
/// Rasterizer-generated system values are intentionally not checked here.
fn mesh_inputs_match(inputs: &[Element], vertex: &[Element], primitive: &[Element]) -> bool {
    inputs.iter().filter(|i| i.arbitrary() && i.used != 0).all(|i| {
        let read = i.relative_mask(i.used);
        vertex.iter().chain(primitive).any(|o| {
            o.arbitrary()
                && i.same_semantic(o)
                && i.comp == o.comp
                // ISG1's mask is read; OSG1/PSG1's mask is never-written.
                && read & !o.relative_mask(!o.used) == 0
        })
    })
}

/// Re-translates a mesh/pixel shader pair for a concrete host pipeline when
/// `ms` alone exceeds D3D12's 32 KiB mesh output limit.
///
/// The linked mesh shader omits arbitrary vertex and primitive outputs that
/// `ps` does not read (preserving all system values and live outputs), and
/// the linked pixel shader omits arbitrary inputs it never reads so D3D12
/// linkage succeeds. Returns `Ok(None)` if `ms` already fits, if no output
/// can be omitted, if the linked mesh still exceeds 32 KiB, or if either
/// linked stage changes its host bindings.
pub fn link_mesh(
    ms_container: &[u8],
    ms: &HostShader,
    ps_container: &[u8],
    ps: &HostShader,
) -> Result<Option<(HostShader, HostShader)>, ShaderError> {
    if ms.stage != HwStage::Ms || ps.stage != HwStage::Ps || mesh_fits(&ms.dxil)? {
        return Ok(None);
    }
    let named = |e: &Element| (e.name.clone(), e.index);
    let inputs = elements(&ps.dxil, FourCC::ISG1)?;
    let vertex = elements(&ms.dxil, FourCC::OSG1)?;
    let primitive = elements(&ms.dxil, FourCC::PSG1)?;
    if !mesh_inputs_match(&inputs, &vertex, &primitive) {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "mesh/pixel signature has an unmatched live input",
        });
    }
    let is_read = |e: &Element| {
        inputs.iter().any(|i| i.arbitrary() && i.used != 0 && i.same_semantic(e))
    };
    let outputs: Vec<(String, u32)> = vertex.iter()
        .filter(|e| e.arbitrary() && !is_read(e))
        .map(named)
        .collect();
    let prims: Vec<(String, u32)> = primitive.iter()
        .filter(|e| e.arbitrary() && !is_read(e))
        .map(named)
        .collect();
    if outputs.is_empty() && prims.is_empty() {
        return Ok(None);
    }
    let unread: Vec<(String, u32)> = inputs
        .iter()
        .filter(|i| i.arbitrary() && i.used == 0)
        .map(named)
        .collect();
    let linked_ms = with_linked(
        Linked {
            inputs: Vec::new(),
            outputs,
            prims,
        },
        || translate(ms_container),
    )?;
    let linked_ps = if unread.is_empty() {
        ps.clone()
    } else {
        with_linked(
            Linked {
                inputs: unread,
                outputs: Vec::new(),
                prims: Vec::new(),
            },
            || translate(ps_container),
        )?
    };
    if !mesh_fits(&linked_ms.dxil)?
        || !bindings_match(ms, &linked_ms)
        || !bindings_match(ps, &linked_ps)
    {
        return Ok(None);
    }
    // Recheck the emitted pair; lowering and signature pruning must not
    // remove a component that the final pixel program still reads.
    if !mesh_inputs_match(
        &elements(&linked_ps.dxil, FourCC::ISG1)?,
        &elements(&linked_ms.dxil, FourCC::OSG1)?,
        &elements(&linked_ms.dxil, FourCC::PSG1)?,
    ) {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "linked mesh/pixel signature lost a live input",
        });
    }
    Ok(Some((linked_ms, linked_ps)))
}

/// Re-translates a mesh shader for a depth-only pipeline (no pixel shader)
/// when `ms` alone exceeds D3D12's 32 KiB mesh output limit.
///
/// Omits all arbitrary (`sv == 0`) vertex and primitive outputs while
/// retaining every system value (`SV_Position`, clip/cull distances,
/// viewport/render-target array indices, etc.). Returns `Ok(None)` if `ms`
/// already fits, if no arbitrary output exists, if the linked mesh still
/// exceeds 32 KiB, or if host bindings change.
pub fn link_mesh_depth_only(
    ms_container: &[u8],
    ms: &HostShader,
) -> Result<Option<HostShader>, ShaderError> {
    if ms.stage != HwStage::Ms || mesh_fits(&ms.dxil)? {
        return Ok(None);
    }
    let named = |e: &Element| (e.name.clone(), e.index);
    let outputs: Vec<(String, u32)> = elements(&ms.dxil, FourCC::OSG1)?
        .iter()
        .filter(|e| e.arbitrary())
        .map(named)
        .collect();
    let prims: Vec<(String, u32)> = elements(&ms.dxil, FourCC::PSG1)?
        .iter()
        .filter(|e| e.arbitrary())
        .map(named)
        .collect();
    if outputs.is_empty() && prims.is_empty() {
        return Ok(None);
    }
    let linked_ms = with_linked(
        Linked {
            inputs: Vec::new(),
            outputs,
            prims,
        },
        || translate(ms_container),
    )?;
    if !mesh_fits(&linked_ms.dxil)? || !bindings_match(ms, &linked_ms) {
        return Ok(None);
    }
    Ok(Some(linked_ms))
}

/// One row decoded from an emitted DXIL signature part (`ISG1`/`OSG1`/`PSG1`).
struct Element {
    name: String,
    index: u32,
    /// System value semantic ID (0 for arbitrary semantics).
    sv: u32,
    comp: u32,
    mask: u8,
    /// ISG1: component read mask; OSG1/PSG1: never-written mask.
    used: u8,
}

impl Element {
    fn arbitrary(&self) -> bool {
        self.sv == 0
    }

    fn same_semantic(&self, other: &Self) -> bool {
        self.index == other.index && self.name.eq_ignore_ascii_case(&other.name)
    }

    // Compare semantic-relative components, not their packed row columns.
    fn relative_mask(&self, bits: u8) -> u8 {
        (bits & self.mask).checked_shr(self.mask.trailing_zeros()).unwrap_or(0)
    }
}

fn elements(dxil: &[u8], fourcc: FourCC) -> Result<Vec<Element>, ShaderError> {
    let c = Container::parse(dxil)?;
    let Some(part) = c.part(fourcc) else {
        return Ok(Vec::new());
    };
    let part = part.data;
    let count = u32_at(part, 0)? as usize;
    let base = u32_at(part, 4)? as usize;
    (0..count)
        .map(|i| {
            let at = base
                .checked_add(32usize.checked_mul(i).ok_or(ShaderError::Malformed("signature overflow"))?)
                .ok_or(ShaderError::Malformed("signature overflow"))?;
            let name_at = u32_at(part, at + 4)? as usize;
            let name = part
                .get(name_at..)
                .and_then(|s| s.split(|&b| b == 0).next())
                .ok_or(ShaderError::Malformed("signature name out of bounds"))?;
            let bytes = part
                .get(at + 24..at + 26)
                .ok_or(ShaderError::Malformed("truncated signature element"))?;
            Ok(Element {
                name: String::from_utf8_lossy(name).into_owned(),
                index: u32_at(part, at + 8)?,
                sv: u32_at(part, at + 12)?,
                comp: u32_at(part, at + 16)?,
                mask: bytes[0],
                used: bytes[1],
            })
        })
        .collect()
}

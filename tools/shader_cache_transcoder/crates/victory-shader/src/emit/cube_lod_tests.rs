//! Cube samples with gradients select their level by the footprint (after
//! DexNom/VIctory 921d8d3b).

use super::host::{Dispatch, Host, Root, View};
use super::intersect_tests::build_compute_shader;
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use windows::Win32::Graphics::Direct3D12::*;

/// The level is the red channel on all six faces so every sample returns
/// its selected mip directly (including the fraction with trilinear filtering).
#[test]
fn guest_cube_gradient_selects_mip_by_footprint() {
    const SIZE: usize = 64;
    const MIPS: u16 = 7;
    let mut words = vec![
        0xBE81_0380,
        0xBE83_0380, // s1, s3 = 0 (upper halves of the tables)
        0xF40C_0400,
        0xFA00_0000, // cube SRV to s[16:23] from s[0:1]
        0xF408_0300,
        0xFA00_0020, // raw output UAV to s[12:15] from s[0:1]+32
        0xF408_0601,
        0xFA00_0000, // sampler to s[24:27] from s[2:3]
        0x7E1E_0280, // v15 = 0 for output byte offsets
    ];
    let cases = [
        // image_sample_d: successive XY footprints (in texels).
        (0x22, 1.0, 0.0, 0.0),
        (0x22, 2.0, 0.0, 1.0),
        (0x22, 16.0, 0.0, 4.0),
        (0x22, 0.000001, 0.0, 0.0),
        (0x22, 0.0, 0.0, 0.0),
        // image_sample_d_cl: an instruction-specified minimum level.
        (0x23, 1.0, 3.0, 3.0),
        (0x23, 16.0, 2.0, 4.0),
        (0x23, 0.0, 2.0, 2.0),
        // image_sample_l and image_sample_lz: the level is given directly.
        (0x24, 0.0, 2.0, 2.0),
        (0x27, 0.0, 0.0, 0.0),
    ];
    for (i, &(op, footprint, lod, _)) in cases.iter().enumerate() {
        let delta = footprint / SIZE as f32;
        let mut addr = Vec::new();
        if op == 0x22 || op == 0x23 {
            addr.extend([delta, 0.0, 0.0, delta]); // derivatives along the face
        }
        addr.extend([1.5f32, 1.5, 0.0]); // positive X face, center
        if op == 0x23 || op == 0x24 {
            addr.push(lod);
        }
        for (reg, value) in addr.iter().enumerate() {
            words.extend([0x7E00_02FF | ((reg as u32) << 17), value.to_bits()]);
        }
        // MIMG, CUBE, dmask:R, v0... inputs, SRV s16, sampler s24, result v10.
        words.extend([0xF000_0118 | (op << 18), 0x00C4_0A00]);
        // buffer_store_dword v10, v15, s[12:15], 0 offen offset:i*4
        words.extend([0xE070_1000 | (i as u32 * 4), 0x8003_0A0F]);
    }
    words.push(0xBF81_0000); // s_endpgm
    let table = |slot, user_data| RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot,
    };
    let range = |kind, at, words, slot, user_data| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: at,
        lower_bound: 0,
        stride: 0,
        dwords: words,
        user_data,
        slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![table(0, 0), table(1, 2)],
        used: vec![
            range(ResourceType::Srv, 0, 8, 0, 0),
            range(ResourceType::Uav, 8, 4, 0, 0),
            range(ResourceType::Sampler, 0, 4, 1, 2),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 3 << 1,
            threads: [1, 1, 1],
        }),
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
    };
    let (shader, _) = build_compute_shader(&native).unwrap();
    let texels: Vec<_> = (0..6)
        .flat_map(|_| {
            (0..MIPS).flat_map(|mip| std::iter::repeat_n([f32::from(mip); 4], (SIZE >> mip).pow(2)))
        })
        .collect();
    let sampler = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxLOD: f32::MAX,
        MaxAnisotropy: 1,
        ..Default::default()
    };
    for (name, warp) in [("WARP", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {name} device; skipped");
            continue;
        };
        let (root, pso) = host.compute_pipeline(&shader).unwrap();
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(
                        0,
                        Root::Constants(vec![0; shader.user_data_dwords() as usize]),
                    )],
                    views: &[
                        View::Cube(SIZE as u32, MIPS, &texels),
                        View::RawUav(cases.len() as u32),
                    ],
                    samplers: &[sampler],
                    groups: [1, 1, 1],
                },
            )
            .unwrap();
        let levels: Vec<_> = out[0].iter().copied().map(f32::from_bits).collect();
        let expected = cases.map(|(_, _, _, mip)| mip);
        assert_eq!(levels.as_slice(), expected, "{name}");
    }
}

/// Cube-array samples pack `face = face_idx + 8 * array_slice` in RDNA2's
/// third coordinate. Verify all 3 slices x 6 faces decode cleanly to the
/// true slice and face across `image_sample_lz`, `image_sample_l`, and
/// `image_sample_d`.
#[test]
fn guest_cube_array_samples_all_slices_and_faces() {
    const SIZE: usize = 8;
    const MIPS: u16 = 2;
    const CUBES: u16 = 3;
    let mut words = vec![
        0xBE81_0380,
        0xBE83_0380, // s1, s3 = 0
        0xF40C_0400,
        0xFA00_0000, // cube-array SRV to s[16:23] from s[0:1]
        0xF408_0300,
        0xFA00_0020, // raw output UAV to s[12:15] from s[0:1]+32
        0xF408_0601,
        0xFA00_0000, // sampler to s[24:27] from s[2:3]
        0x7E1E_0280, // v15 = 0 for output byte offsets
    ];
    let mut expected = Vec::new();
    let mut out_idx = 0u32;
    for slice in 0..u32::from(CUBES) {
        for face in 0..6u32 {
            // Test lz (mip 0) on all 18 slice x face pairs, plus explicit mip 1
            // via image_sample_l on slice 2 face 5 and image_sample_d on slice 1 face 3.
            let op = if slice == 2 && face == 5 {
                0x24u32 // image_sample_l (mip 1)
            } else if slice == 1 && face == 3 {
                0x22u32 // image_sample_d (footprint 2 texels -> mip 1)
            } else {
                0x27u32 // image_sample_lz (mip 0)
            };
            let mip = if op == 0x27 { 0u32 } else { 1u32 };
            let mut reg = 0u32;
            if op == 0x22 {
                let delta = 2.0f32 / SIZE as f32;
                for val in [delta, 0.0, 0.0, delta] {
                    words.extend([0x7E00_02FF | (reg << 17), val.to_bits()]);
                    reg += 1;
                }
            }
            // s, t = 1.5 (face center)
            words.extend([0x7E00_02FF | (reg << 17), 1.5f32.to_bits()]);
            reg += 1;
            words.extend([0x7E00_02FF | (reg << 17), 1.5f32.to_bits()]);
            reg += 1;
            // face_reg = face_idx + 8.0 * slice via v_add_f32 (same cube-array pattern as RDNA2)
            let face_reg = reg;
            let tmp_reg = 9u32;
            words.extend([0x7E00_02FF | (face_reg << 17), (face as f32).to_bits()]);
            words.extend([
                0x7E00_02FF | (tmp_reg << 17),
                ((8 * slice) as f32).to_bits(),
            ]);
            // v_add_f32 v[face_reg], v[face_reg], v[tmp_reg]
            words.push(0x0600_0000 | (face_reg << 17) | (tmp_reg << 9) | (0x100 + face_reg));
            reg += 1;
            if op == 0x24 {
                words.extend([0x7E00_02FF | (reg << 17), 1.0f32.to_bits()]);
            }
            // MIMG, CUBE, dmask:R, v0... inputs, SRV s16, sampler s24, result v10.
            words.extend([0xF000_0118 | (op << 18), 0x00C4_0A00]);
            // buffer_store_dword v10, v15, s[12:15], 0 offen offset:out_idx*4
            words.extend([0xE070_1000 | (out_idx * 4), 0x8003_0A0F]);
            expected.push((slice * 100 + face * 10 + mip + 1) as f32);
            out_idx += 1;
        }
    }
    words.push(0xBF81_0000); // s_endpgm
    let table = |slot, user_data| RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot,
    };
    let range = |kind, at, words, slot, user_data| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: at,
        lower_bound: 0,
        stride: 0,
        dwords: words,
        user_data,
        slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![table(0, 0), table(1, 2)],
        used: vec![
            range(ResourceType::Srv, 0, 8, 0, 0),
            range(ResourceType::Uav, 8, 4, 0, 0),
            range(ResourceType::Sampler, 0, 4, 1, 2),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 3 << 1,
            threads: [1, 1, 1],
        }),
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
    };
    let (shader, _) = build_compute_shader(&native).unwrap();
    let texels: Vec<_> = (0..u32::from(CUBES))
        .flat_map(|slice| {
            (0..6u32).flat_map(move |face| {
                (0..u32::from(MIPS)).flat_map(move |mip| {
                    let val = (slice * 100 + face * 10 + mip + 1) as f32;
                    std::iter::repeat_n([val; 4], (SIZE >> mip).pow(2))
                })
            })
        })
        .collect();
    let sampler = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxLOD: f32::MAX,
        MaxAnisotropy: 1,
        ..Default::default()
    };
    let mut ran = 0usize;
    for (name, warp) in [("WARP", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {name} device; skipped");
            continue;
        };
        let (root, pso) = host.compute_pipeline(&shader).unwrap();
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(
                        0,
                        Root::Constants(vec![0; shader.user_data_dwords() as usize]),
                    )],
                    views: &[
                        View::CubeArray(SIZE as u32, MIPS, CUBES, &texels),
                        View::RawUav(expected.len() as u32),
                    ],
                    samplers: &[sampler],
                    groups: [1, 1, 1],
                },
            )
            .unwrap();
        let got: Vec<_> = out[0].iter().copied().map(f32::from_bits).collect();
        assert_eq!(got, expected, "{name}");
        ran += 1;
    }
    assert!(ran > 0, "no SM 6.6 device available");
}

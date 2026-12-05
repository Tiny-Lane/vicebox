use super::host::{Dispatch, Host, Root, View};
use super::intersect_tests::build_compute_shader;
use super::sampler::StaticSampler;
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};

#[test]
fn explicit_mip_gather_respects_static_zero_border() {
    let mut words = vec![
        0xBE81_0380, // s1 = 0 (upper half of the table address)
        0xF40C_0400,
        0xFA00_0000, // 2D SRV in s[16:23]
        0xF408_0300,
        0xFA00_0020, // output UAV in s[12:15]
        0x7E1E_0280, // v15 = 0 for output byte offsets
    ];
    // Immediate sampler at s[24:27]: U border, V/W clamp, opaque black.
    let sampler = [6 | (2 << 3) | (2 << 6), 0, 0, 0x4000_0000];
    for (i, word) in sampler.into_iter().enumerate() {
        words.extend([0xBE80_03FF | ((24 + i as u32) << 16), word]);
    }
    let cases = [
        // Left edge of the texture, with two valid interior rows.
        (0x44, None, 0.0_f32, [0.0, 3.0, 1.0, 0.0]),
        // Signed (+1,-1) offset. U steps past the right edge and V clamps.
        (0x54, Some(1 | (63 << 8)), 0.5, [2.0, 0.0, 0.0, 2.0]),
    ];
    for (i, &(op, offset, u, _)) in cases.iter().enumerate() {
        let addr = offset
            .into_iter()
            .chain([u.to_bits(), 0.5_f32.to_bits(), 0]);
        for (reg, bits) in addr.enumerate() {
            words.extend([0x7E00_02FF | ((reg as u32) << 17), bits]);
        }
        // MIMG Texture2D, dmask:R, v0... addresses, result v10-v13.
        words.extend([0xF000_0108 | (op << 18), 0x00C4_0A00]);
        for tap in 0..4_u32 {
            let at = (i as u32 * 4 + tap) * 4;
            words.extend([0xE070_1000 | at, 0x8003_000F | ((10 + tap) << 8)]);
        }
    }
    words.push(0xBF81_0000); // s_endpgm

    let range = |kind, at, dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: at,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data: 0,
        slot: 0,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![
            range(ResourceType::Srv, 0, 8),
            range(ResourceType::Uav, 8, 4),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1,
            threads: [1, 1, 1],
        }),
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
    };
    let (mut shader, _) = build_compute_shader(&native).unwrap();
    assert_eq!(shader.samplers, [sampler]);
    shader.static_samplers = vec![StaticSampler::from_words(sampler)];

    let texels = [1.0, 2.0, 3.0, 4.0].map(|red| [red, 0.0, 0.0, 1.0]);
    let expected: Vec<_> = cases.into_iter().flat_map(|(_, _, _, taps)| taps).collect();
    let _lock = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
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
                        View::Texture(2, 2, &texels),
                        View::RawUav(expected.len() as u32),
                    ],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap();
        let taps: Vec<_> = out[0].iter().copied().map(f32::from_bits).collect();
        assert_eq!(taps, expected, "{name}");
    }
}

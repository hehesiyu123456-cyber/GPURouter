// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Real RTX 3070 integration tests for `gpurouter-engine` Wave 2A pipeline.

use gpurouter_cuda::ffi::loaded_module_names;
use gpurouter_engine::{
    collapse_collinear, deduplicate_vias, route_board, run_exact_drc, smooth_route,
    EngineBoardInput, EngineDesignRules, EngineKeepout, EngineLayerSpec, EngineNet, EnginePad,
    EnginePadShape, EngineRouteConfig, EngineTrack, EngineVia, PreferredDir, WavefrontKernelMode,
};

fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<[f64; 2]> {
    vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
}

fn smd_pad(id: &str, net: &str, comp: u32, x: f64, y: f64, layer: usize) -> EnginePad {
    EnginePad {
        id: id.to_owned(),
        net: net.to_owned(),
        component_id: comp,
        x,
        y,
        layers: vec![layer],
        drill_diameter: 0.0,
        shape: EnginePadShape::Rect {
            width: 24.0,
            height: 24.0,
            rotation_deg: 0.0,
        },
    }
}

fn th_pad(id: &str, net: &str, comp: u32, x: f64, y: f64, n_layers: usize) -> EnginePad {
    EnginePad {
        id: id.to_owned(),
        net: net.to_owned(),
        component_id: comp,
        x,
        y,
        layers: (0..n_layers).collect(),
        drill_diameter: 14.0,
        shape: EnginePadShape::Circle { diameter: 30.0 },
    }
}

/// 2-layer crossing board with 4 intersecting nets and a central keepout.
fn board_2l_crossing() -> EngineBoardInput {
    let rules = EngineDesignRules {
        clearance_pad_track: 6.0,
        clearance_track_track: 6.0,
        clearance_via_track: 6.0,
        clearance_via_via: 6.0,
        clearance_hole_track: 7.0,
        clearance_hole_hole: 12.0,
        clearance_keepout: 10.0,
        clearance_copper_edge: 10.0,
        default_track_width: 6.0,
        default_via_diameter: 18.0,
        default_via_drill: 10.0,
        pitch_mil: 8.0,
    };
    let pads = vec![
        smd_pad("H1_A", "N_H1", 1, 56.0, 120.0, 0),
        smd_pad("H1_B", "N_H1", 2, 344.0, 120.0, 0),
        smd_pad("H2_A", "N_H2", 3, 56.0, 200.0, 0),
        smd_pad("H2_B", "N_H2", 4, 344.0, 200.0, 0),
        smd_pad("V1_A", "N_V1", 5, 160.0, 56.0, 0),
        smd_pad("V1_B", "N_V1", 6, 160.0, 264.0, 0),
        smd_pad("V2_A", "N_V2", 7, 240.0, 56.0, 0),
        smd_pad("V2_B", "N_V2", 8, 240.0, 264.0, 0),
    ];
    let nets = vec![
        EngineNet {
            name: "N_H1".to_owned(),
            width_mil: 6.0,
            clearance_mil: 6.0,
            pad_ids: vec!["H1_A".to_owned(), "H1_B".to_owned()],
            priority: 10,
            is_diff_pair: false,
            is_power: false,
        },
        EngineNet {
            name: "N_H2".to_owned(),
            width_mil: 6.0,
            clearance_mil: 6.0,
            pad_ids: vec!["H2_A".to_owned(), "H2_B".to_owned()],
            priority: 10,
            is_diff_pair: false,
            is_power: false,
        },
        EngineNet {
            name: "N_V1".to_owned(),
            width_mil: 6.0,
            clearance_mil: 6.0,
            pad_ids: vec!["V1_A".to_owned(), "V1_B".to_owned()],
            priority: 5,
            is_diff_pair: false,
            is_power: false,
        },
        EngineNet {
            name: "N_V2".to_owned(),
            width_mil: 6.0,
            clearance_mil: 6.0,
            pad_ids: vec!["V2_A".to_owned(), "V2_B".to_owned()],
            priority: 5,
            is_diff_pair: false,
            is_power: false,
        },
    ];
    EngineBoardInput {
        name: "TEST_2L_CROSSING".to_owned(),
        outline: rect(0.0, 0.0, 400.0, 320.0),
        layers: vec![
            EngineLayerSpec {
                index: 0,
                name: "F.Cu".to_owned(),
                preferred_dir: PreferredDir::Horizontal,
            },
            EngineLayerSpec {
                index: 1,
                name: "B.Cu".to_owned(),
                preferred_dir: PreferredDir::Vertical,
            },
        ],
        rules,
        pads,
        keepouts: vec![EngineKeepout {
            id: "KO_CENTER".to_owned(),
            net: None,
            layers: vec![0, 1],
            polygon: rect(184.0, 144.0, 216.0, 176.0),
        }],
        pour_regions: Vec::new(),
        pour_nets: Vec::new(),
        locked_tracks: Vec::new(),
        locked_vias: Vec::new(),
        nets,
    }
}

/// 4-layer congested board with 4-pin & 3-pin multi-source nets, keepout, and locked copper.
fn board_4l_congested() -> EngineBoardInput {
    let rules = EngineDesignRules {
        clearance_pad_track: 6.0,
        clearance_track_track: 6.0,
        clearance_via_track: 6.0,
        clearance_via_via: 6.0,
        clearance_hole_track: 7.0,
        clearance_hole_hole: 12.0,
        clearance_keepout: 10.0,
        clearance_copper_edge: 10.0,
        default_track_width: 6.0,
        default_via_diameter: 18.0,
        default_via_drill: 10.0,
        pitch_mil: 8.0,
    };
    let pads = vec![
        // 4-pin multi-source clock tree
        th_pad("CLK_1", "CLK_TREE", 1, 64.0, 64.0, 4),
        smd_pad("CLK_2", "CLK_TREE", 2, 224.0, 80.0, 0),
        smd_pad("CLK_3", "CLK_TREE", 3, 416.0, 96.0, 2),
        smd_pad("CLK_4", "CLK_TREE", 4, 240.0, 320.0, 1),
        // 3-pin multi-source bus
        smd_pad("BUS_1", "BUS_3PIN", 5, 64.0, 240.0, 0),
        smd_pad("BUS_2", "BUS_3PIN", 6, 304.0, 240.0, 0),
        smd_pad("BUS_3", "BUS_3PIN", 7, 432.0, 312.0, 3),
        // Crossing 2-pin signal nets
        smd_pad("SA_1", "SIG_A", 8, 128.0, 56.0, 0),
        smd_pad("SA_2", "SIG_A", 9, 128.0, 344.0, 0),
        smd_pad("SB_1", "SIG_B", 10, 360.0, 56.0, 0),
        smd_pad("SB_2", "SIG_B", 11, 360.0, 344.0, 0),
        smd_pad("SC_1", "SIG_C", 12, 56.0, 152.0, 0),
        smd_pad("SC_2", "SIG_C", 13, 440.0, 152.0, 0),
    ];
    let nets = vec![
        EngineNet {
            name: "CLK_TREE".to_owned(),
            width_mil: 6.0,
            clearance_mil: 6.0,
            pad_ids: vec![
                "CLK_1".to_owned(),
                "CLK_2".to_owned(),
                "CLK_3".to_owned(),
                "CLK_4".to_owned(),
            ],
            priority: 20,
            is_diff_pair: false,
            is_power: false,
        },
        EngineNet {
            name: "BUS_3PIN".to_owned(),
            width_mil: 6.0,
            clearance_mil: 6.0,
            pad_ids: vec!["BUS_1".to_owned(), "BUS_2".to_owned(), "BUS_3".to_owned()],
            priority: 15,
            is_diff_pair: false,
            is_power: false,
        },
        EngineNet {
            name: "SIG_A".to_owned(),
            width_mil: 6.0,
            clearance_mil: 6.0,
            pad_ids: vec!["SA_1".to_owned(), "SA_2".to_owned()],
            priority: 10,
            is_diff_pair: false,
            is_power: false,
        },
        EngineNet {
            name: "SIG_B".to_owned(),
            width_mil: 6.0,
            clearance_mil: 6.0,
            pad_ids: vec!["SB_1".to_owned(), "SB_2".to_owned()],
            priority: 10,
            is_diff_pair: false,
            is_power: false,
        },
        EngineNet {
            name: "SIG_C".to_owned(),
            width_mil: 6.0,
            clearance_mil: 6.0,
            pad_ids: vec!["SC_1".to_owned(), "SC_2".to_owned()],
            priority: 5,
            is_diff_pair: false,
            is_power: false,
        },
    ];
    EngineBoardInput {
        name: "TEST_4L_CONGESTED".to_owned(),
        outline: rect(0.0, 0.0, 500.0, 400.0),
        layers: vec![
            EngineLayerSpec {
                index: 0,
                name: "L1_Top".to_owned(),
                preferred_dir: PreferredDir::Horizontal,
            },
            EngineLayerSpec {
                index: 1,
                name: "L2_Inner1".to_owned(),
                preferred_dir: PreferredDir::Vertical,
            },
            EngineLayerSpec {
                index: 2,
                name: "L3_Inner2".to_owned(),
                preferred_dir: PreferredDir::Horizontal,
            },
            EngineLayerSpec {
                index: 3,
                name: "L4_Bottom".to_owned(),
                preferred_dir: PreferredDir::Vertical,
            },
        ],
        rules,
        pads,
        keepouts: vec![EngineKeepout {
            id: "KO_SLOT".to_owned(),
            net: None,
            layers: vec![0, 1, 2, 3],
            polygon: rect(216.0, 168.0, 280.0, 208.0),
        }],
        pour_regions: Vec::new(),
        pour_nets: Vec::new(),
        locked_tracks: vec![EngineTrack {
            net: "LOCKED_BAR".to_owned(),
            layer: 0,
            points: vec![[176.0, 120.0], [320.0, 120.0]],
            width: 8.0,
            locked: true,
        }],
        locked_vias: Vec::new(),
        nets,
    }
}

fn assert_clean_result(label: &str, res: &gpurouter_engine::EngineRouteResult) {
    println!(
        "[{label}] gpu='{}' nets={}/{} pf_iters={} conflicts={} wf_launches={} fd_launches={} tracks={} vias={} smooth_segs={}->{} smooth_vias={}->{} drc=(clr={},edge={},dang={},unconn={}) drc_ms={:.2} elapsed_ms={:.2} vram_peak={:.2}MiB vram_delta={:.2}MiB sha256={}",
        res.gpu_device_name,
        res.completed_nets,
        res.total_nets,
        res.pf_iters_run,
        res.conflicts_remaining,
        res.gpu_wavefront_launches,
        res.gpu_demand_kernel_launches,
        res.tracks.len(),
        res.vias.len(),
        res.smooth_segments_before,
        res.smooth_segments_after,
        res.smooth_vias_before,
        res.smooth_vias_after,
        res.drc.clearance_violations,
        res.drc.edge_violations,
        res.drc.dangling_count,
        res.drc.unconnected_count,
        res.drc.total_drc_ms,
        res.elapsed_ms,
        res.vram_peak_tracked_bytes as f64 / (1024.0 * 1024.0),
        (res.vram_free_before_bytes as f64 - res.vram_free_after_bytes as f64) / (1024.0 * 1024.0),
        &res.deterministic_sha256[..16],
    );
    if !res.drc.is_clean() {
        for v in res.drc.violations.iter().take(10) {
            println!(
                "  DRC VIOL: {} {} vs {} on {} @ ({:.1},{:.1}) meas={:.2} req={:.2}",
                v.sub_type, v.net_a, v.net_b, v.layer, v.x, v.y, v.measured_mil, v.required_mil
            );
        }
    }
    assert_eq!(res.completed_nets, res.total_nets, "{label}: incomplete routing");
    assert_eq!(res.conflicts_remaining, 0, "{label}: grid conflicts remain");
    assert!(res.drc.is_clean(), "{label}: ExactDRC not 0/0/0");
    assert!(res.gpu_wavefront_launches > 0, "{label}: expected GPU wavefront launches");
    assert!(res.gpu_demand_kernel_launches > 0, "{label}: expected GPU demand launches");
    assert!(
        res.vram_free_after_bytes + 8 * 1024 * 1024 >= res.vram_free_before_bytes,
        "{label}: VRAM leak detected before={} after={}",
        res.vram_free_before_bytes,
        res.vram_free_after_bytes
    );
}

#[test]
fn test_2l_crossing_isotropic_exact_drc_clean() {
    let board = board_2l_crossing();
    let cfg = EngineRouteConfig {
        pitch_mil: 8.0,
        kernel_mode: WavefrontKernelMode::IsotropicResident,
        vram_limit_gb: 6,
        ..EngineRouteConfig::default()
    };
    let res = route_board(&board, &cfg).expect("route_board 2L");
    assert_clean_result("2L_ISO", &res);
}

#[test]
fn test_4l_congested_multisource_determinism_and_vram() {
    let board = board_4l_congested();
    let cfg = EngineRouteConfig {
        pitch_mil: 8.0,
        kernel_mode: WavefrontKernelMode::IsotropicResident,
        enable_multisource: true,
        vram_limit_gb: 6,
        ..EngineRouteConfig::default()
    };
    let run1 = route_board(&board, &cfg).expect("route_board 4L run1");
    assert_clean_result("4L_MS_R1", &run1);

    let run2 = route_board(&board, &cfg).expect("route_board 4L run2");
    assert_clean_result("4L_MS_R2", &run2);

    assert_eq!(
        run1.deterministic_sha256, run2.deterministic_sha256,
        "4L deterministic SHA-256 mismatch between two independent runs"
    );
    println!(
        "[DETERMINISM] 4L dual-run SHA-256 match: {}",
        run1.deterministic_sha256
    );
}

#[test]
fn test_directional_v24_and_v22_kernels_on_2l() {
    let board = board_2l_crossing();
    let cfg_v24 = EngineRouteConfig {
        pitch_mil: 8.0,
        kernel_mode: WavefrontKernelMode::DirectionalV24,
        max_wf_iters: 256,
        vram_limit_gb: 6,
        ..EngineRouteConfig::default()
    };
    let res_v24 = route_board(&board, &cfg_v24).expect("route_board 2L DirectionalV24");
    assert_clean_result("2L_DIR_V24", &res_v24);

    let cfg_v22 = EngineRouteConfig {
        pitch_mil: 8.0,
        kernel_mode: WavefrontKernelMode::DirectionalV22,
        max_wf_iters: 256,
        vram_limit_gb: 6,
        ..EngineRouteConfig::default()
    };
    let res_v22 = route_board(&board, &cfg_v22).expect("route_board 2L DirectionalV22");
    assert_clean_result("2L_DIR_V22", &res_v22);
}

#[test]
fn test_post_smooth_and_via_reduction() {
    let pts = vec![
        [0.0, 0.0],
        [10.0, 0.0],
        [20.0, 0.0],
        [30.0, 0.0],
        [30.0, 10.0],
    ];
    let merged = collapse_collinear(&pts, 1e-4);
    assert_eq!(merged, vec![[0.0, 0.0], [30.0, 0.0], [30.0, 10.0]]);

    let dup_vias = vec![
        EngineVia {
            net: "N1".to_owned(),
            x: 100.0,
            y: 100.0,
            start_layer: 0,
            end_layer: 1,
            diameter: 18.0,
            drill: 10.0,
            locked: false,
        },
        EngineVia {
            net: "N1".to_owned(),
            x: 100.05,
            y: 100.0,
            start_layer: 0,
            end_layer: 1,
            diameter: 18.0,
            drill: 10.0,
            locked: false,
        },
    ];
    assert_eq!(deduplicate_vias(&dup_vias, 0.25).len(), 1);

    // Simple 2L board where a redundant L0->L1->L0 detour collapses cleanly to L0.
    let board = EngineBoardInput {
        name: "TEST_SMOOTH".to_owned(),
        outline: rect(0.0, 0.0, 300.0, 200.0),
        layers: vec![
            EngineLayerSpec {
                index: 0,
                name: "F.Cu".to_owned(),
                preferred_dir: PreferredDir::Horizontal,
            },
            EngineLayerSpec {
                index: 1,
                name: "B.Cu".to_owned(),
                preferred_dir: PreferredDir::Vertical,
            },
        ],
        rules: EngineDesignRules::default(),
        pads: vec![
            smd_pad("P1", "N1", 1, 50.0, 100.0, 0),
            smd_pad("P2", "N1", 2, 250.0, 100.0, 0),
        ],
        keepouts: Vec::new(),
        pour_regions: Vec::new(),
        pour_nets: Vec::new(),
        locked_tracks: Vec::new(),
        locked_vias: Vec::new(),
        nets: vec![EngineNet {
            name: "N1".to_owned(),
            width_mil: 6.0,
            clearance_mil: 6.05,
            pad_ids: vec!["P1".to_owned(), "P2".to_owned()],
            priority: 1,
            is_diff_pair: false,
            is_power: false,
        }],
    };
    let mut tracks = vec![
        EngineTrack {
            net: "N1".to_owned(),
            layer: 0,
            points: vec![[50.0, 100.0], [80.0, 100.0], [110.0, 100.0]],
            width: 6.0,
            locked: false,
        },
        EngineTrack {
            net: "N1".to_owned(),
            layer: 1,
            points: vec![[110.0, 100.0], [190.0, 100.0]],
            width: 6.0,
            locked: false,
        },
        EngineTrack {
            net: "N1".to_owned(),
            layer: 0,
            points: vec![[190.0, 100.0], [250.0, 100.0]],
            width: 6.0,
            locked: false,
        },
    ];
    let mut vias = vec![
        EngineVia {
            net: "N1".to_owned(),
            x: 110.0,
            y: 100.0,
            start_layer: 0,
            end_layer: 1,
            diameter: 18.0,
            drill: 10.0,
            locked: false,
        },
        EngineVia {
            net: "N1".to_owned(),
            x: 190.0,
            y: 100.0,
            start_layer: 0,
            end_layer: 1,
            diameter: 18.0,
            drill: 10.0,
            locked: false,
        },
    ];
    let (sb, sa, vb, va) = smooth_route(&board, &mut tracks, &mut vias, true, true);
    assert!(sa < sb, "expected collinear merge to reduce segments ({sb} -> {sa})");
    assert_eq!(vb, 2);
    assert_eq!(va, 0, "expected redundant via pair to be eliminated");
    let drc = run_exact_drc(&board, &tracks, &vias);
    assert!(drc.is_clean(), "smoothed route must remain ExactDRC 0/0/0");
    println!("[SMOOTH] segs={sb}->{sa} vias={vb}->{va} ExactDRC=0/0/0");
}

#[test]
fn test_zero_python_zero_nvrtc_in_engine() {
    let mods = loaded_module_names();
    for m in &mods {
        let lower = m.to_ascii_lowercase();
        assert!(!lower.contains("python"), "Python DLL mapped: {m}");
        assert!(!lower.contains("nvrtc"), "NVRTC DLL mapped: {m}");
        assert!(!lower.contains("cupy"), "CuPy module mapped: {m}");
    }
    println!("[RUNTIME CHECK] engine loaded {} modules; zero python/nvrtc/cupy", mods.len());
}

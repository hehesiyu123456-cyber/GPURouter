// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Wave 2A-2 full engineering pipeline tests on real RTX 3070.

use std::collections::BTreeSet;

use gpurouter_cuda::ffi::loaded_module_names;
use gpurouter_engine::{
    apply_bus_iron, apply_diff_length_match, apply_human_width, collapse_micro_stairs,
    grade_board_net_widths, ipc2152_width_mil, plan_board_fanout, plan_routing_order,
    relax_blocked_net_widths, run_exact_drc, run_pipeline, BusIronConfig, EngineBoardInput,
    EngineDesignRules, EngineLayerSpec, EngineNet, EnginePad, EnginePadShape, EngineTrack,
    EngineVia, PipelineConfig, PipelineMode, PreferredDir, VecObserver, WidthProfile,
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
            width: 16.0,
            height: 16.0,
            rotation_deg: 0.0,
        },
    }
}

fn two_layer_spec() -> Vec<EngineLayerSpec> {
    vec![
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
    ]
}

#[test]
fn test_bus_iron_improves_spacing_and_exact_drc_clean() {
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
        pitch_mil: 4.0,
    };
    let ys = [80.0f64, 98.0, 134.0, 156.0]; // intentionally uneven lane gaps: 18, 36, 22
    let mut pads = Vec::new();
    let mut nets = Vec::new();
    let mut tracks = Vec::new();
    for (i, &y) in ys.iter().enumerate() {
        let name = format!("DATA{i}");
        let pa = format!("U1_{i}");
        let pb = format!("U2_{i}");
        pads.push(smd_pad(&pa, &name, 1, 60.0, y, 0));
        pads.push(smd_pad(&pb, &name, 2, 340.0, y, 0));
        nets.push(EngineNet {
            name: name.clone(),
            width_mil: 6.0,
            clearance_mil: 6.0,
            pad_ids: vec![pa, pb],
            priority: 10,
            is_diff_pair: false,
            is_power: false,
        });
        tracks.push(EngineTrack {
            net: name,
            layer: 0,
            points: vec![[60.0, y], [160.0, y], [240.0, y], [340.0, y]],
            width: 6.0,
            locked: false,
        });
    }
    let board = EngineBoardInput {
        name: "TEST_BUS_IRON".to_owned(),
        outline: rect(0.0, 0.0, 400.0, 240.0),
        layers: two_layer_spec(),
        rules,
        pads,
        keepouts: Vec::new(),
        pour_regions: Vec::new(),
        pour_nets: Vec::new(),
        locked_tracks: Vec::new(),
        locked_vias: Vec::new(),
        nets,
    };
    let cfg = BusIronConfig::default();
    assert!(cfg.enabled, "bus iron MUST default ON");
    let rep = apply_bus_iron(&board, &mut tracks, &[], &cfg);
    let drc = run_exact_drc(&board, &tracks, &[]);
    println!(
        "[BUS_IRON] groups={} shifted={} jogs={} stddev={:.3}->{:.3} corners={}->{} reverted={} ExactDRC={}/{}/{}/{}",
        rep.groups_found,
        rep.chains_shifted,
        rep.jogs_collapsed,
        rep.spacing_stddev_before,
        rep.spacing_stddev_after,
        rep.corners_before,
        rep.corners_after,
        rep.reverted,
        drc.clearance_violations,
        drc.edge_violations,
        drc.dangling_count,
        drc.unconnected_count
    );
    assert_eq!(rep.groups_found, 1);
    assert!(rep.chains_shifted > 0);
    assert!(rep.spacing_stddev_after < rep.spacing_stddev_before);
    assert!(drc.is_clean(), "bus iron must keep ExactDRC 0/0/0/0");
}

#[test]
fn test_diff_pair_length_matching_reduces_skew_and_drc_clean() {
    let rules = EngineDesignRules {
        pitch_mil: 4.0,
        ..EngineDesignRules::default()
    };
    let board = EngineBoardInput {
        name: "TEST_DIFF_TUNE".to_owned(),
        outline: rect(0.0, 0.0, 420.0, 260.0),
        layers: two_layer_spec(),
        rules,
        pads: vec![
            smd_pad("U1_P", "USB_P", 1, 60.0, 120.0, 0),
            smd_pad("U2_P", "USB_P", 2, 340.0, 120.0, 0),
            smd_pad("U1_N", "USB_N", 1, 60.0, 160.0, 0),
            smd_pad("U2_N", "USB_N", 2, 340.0, 160.0, 0),
        ],
        keepouts: Vec::new(),
        pour_regions: Vec::new(),
        pour_nets: Vec::new(),
        locked_tracks: Vec::new(),
        locked_vias: Vec::new(),
        nets: vec![
            EngineNet {
                name: "USB_P".to_owned(),
                width_mil: 5.0,
                clearance_mil: 6.0,
                pad_ids: vec!["U1_P".to_owned(), "U2_P".to_owned()],
                priority: 90,
                is_diff_pair: true,
                is_power: false,
            },
            EngineNet {
                name: "USB_N".to_owned(),
                width_mil: 5.0,
                clearance_mil: 6.0,
                pad_ids: vec!["U1_N".to_owned(), "U2_N".to_owned()],
                priority: 90,
                is_diff_pair: true,
                is_power: false,
            },
        ],
    };
    // USB_N is ~40 mil longer than USB_P (detour hump below y=160).
    let mut tracks = vec![
        EngineTrack {
            net: "USB_P".to_owned(),
            layer: 0,
            points: vec![[60.0, 120.0], [340.0, 120.0]],
            width: 5.0,
            locked: false,
        },
        EngineTrack {
            net: "USB_N".to_owned(),
            layer: 0,
            points: vec![
                [60.0, 160.0],
                [140.0, 160.0],
                [140.0, 180.0],
                [260.0, 180.0],
                [260.0, 160.0],
                [340.0, 160.0],
            ],
            width: 5.0,
            locked: false,
        },
    ];
    let rep = apply_diff_length_match(&board, &mut tracks, &[], 5.0, true);
    let drc = run_exact_drc(&board, &tracks, &[]);
    println!(
        "[DIFF_PAIR] pairs={} tuned={} meanders={} added={:.2}mil skew={:.2}->{:.2}mil reverted={} ExactDRC={}/{}/{}/{}",
        rep.pairs_found,
        rep.pairs_tuned,
        rep.meanders_added,
        rep.total_added_mil,
        rep.skew_before_mil,
        rep.skew_after_mil,
        rep.reverted,
        drc.clearance_violations,
        drc.edge_violations,
        drc.dangling_count,
        drc.unconnected_count
    );
    assert_eq!(rep.pairs_found, 1);
    assert_eq!(rep.pairs_tuned, 1);
    assert!(rep.skew_after_mil < rep.skew_before_mil);
    assert!(rep.skew_after_mil <= 5.0);
    assert!(drc.is_clean(), "diff-pair tuning must remain ExactDRC 0/0/0/0");
}

#[test]
fn test_ipc2152_width_grading_and_adaptive_relax() {
    let w_ext_1a = ipc2152_width_mil(1.0, 1.0, 10.0, true);
    let w_int_1a = ipc2152_width_mil(1.0, 1.0, 10.0, false);
    let w_ext_3a = ipc2152_width_mil(3.0, 1.0, 10.0, true);
    assert!(w_int_1a > w_ext_1a, "internal layer needs wider trace than external");
    assert!(w_ext_3a > w_ext_1a, "3A needs wider trace than 1A");
    println!(
        "[IPC-2152] 1A ext={:.2}mil int={:.2}mil 3A ext={:.2}mil",
        w_ext_1a, w_int_1a, w_ext_3a
    );

    let board = EngineBoardInput {
        name: "TEST_WIDTH".to_owned(),
        outline: rect(0.0, 0.0, 300.0, 200.0),
        layers: two_layer_spec(),
        rules: EngineDesignRules::default(),
        pads: vec![
            smd_pad("C1_1", "VCC_3V3", 1, 60.0, 60.0, 0),
            smd_pad("U1_1", "VCC_3V3", 2, 240.0, 60.0, 0),
            smd_pad("U1_2", "SIG_X", 2, 60.0, 140.0, 0),
            smd_pad("U2_2", "SIG_X", 3, 240.0, 140.0, 0),
        ],
        keepouts: Vec::new(),
        pour_regions: Vec::new(),
        pour_nets: Vec::new(),
        locked_tracks: Vec::new(),
        locked_vias: Vec::new(),
        nets: vec![
            EngineNet {
                name: "VCC_3V3".to_owned(),
                width_mil: 18.0,
                clearance_mil: 6.05,
                pad_ids: vec!["C1_1".to_owned(), "U1_1".to_owned()],
                priority: 10,
                is_diff_pair: false,
                is_power: true,
            },
            EngineNet {
                name: "SIG_X".to_owned(),
                width_mil: 10.0,
                clearance_mil: 6.05,
                pad_ids: vec!["U1_2".to_owned(), "U2_2".to_owned()],
                priority: 5,
                is_diff_pair: false,
                is_power: false,
            },
        ],
    };

    let order = plan_routing_order(&board);
    assert!(order.decap_nets.contains("VCC_3V3"));
    assert_eq!(order.ordered_nets[0], "VCC_3V3");

    let mut graded = grade_board_net_widths(&board, &WidthProfile::default());
    let mut blocked = BTreeSet::new();
    blocked.insert("SIG_X".to_owned());
    let relaxed = relax_blocked_net_widths(&mut graded, &blocked, 0.5);
    assert!(relaxed);
    let sig_w = graded.nets.iter().find(|n| n.name == "SIG_X").unwrap().width_mil;
    let pwr_w = graded.nets.iter().find(|n| n.name == "VCC_3V3").unwrap().width_mil;
    assert!(sig_w < 10.0 && sig_w >= 6.0);
    assert!((pwr_w - 18.0).abs() < 1e-3, "unblocked power net must stay widened ({pwr_w})");

    let mut tracks = vec![
        EngineTrack {
            net: "VCC_3V3".to_owned(),
            layer: 0,
            points: vec![[60.0, 60.0], [240.0, 60.0]],
            width: 8.0,
            locked: false,
        },
        EngineTrack {
            net: "SIG_X".to_owned(),
            layer: 0,
            points: vec![[60.0, 140.0], [240.0, 140.0]],
            width: 10.0,
            locked: false,
        },
    ];
    let wrep = apply_human_width(&board, &mut tracks, &[], &WidthProfile::default(), true);
    assert!(wrep.applied);
    assert!(run_exact_drc(&board, &tracks, &[]).is_clean());
    println!(
        "[WIDTH] order={:?} relaxed_sig={:.2}mil unblocked_pwr={:.2}mil segs_changed={}",
        order.ordered_nets, sig_w, pwr_w, wrep.segments_changed
    );
}

#[test]
fn test_micro_stair_collapse_reduces_vertices_and_drc_clean() {
    let board = EngineBoardInput {
        name: "TEST_MICRO_STAIR".to_owned(),
        outline: rect(0.0, 0.0, 200.0, 160.0),
        layers: two_layer_spec(),
        rules: EngineDesignRules::default(),
        pads: vec![
            smd_pad("P1", "N1", 1, 50.0, 80.0, 0),
            smd_pad("P2", "N1", 2, 150.0, 86.0, 0),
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
    let mut tracks = vec![EngineTrack {
        net: "N1".to_owned(),
        layer: 0,
        points: vec![
            [50.0, 80.0],
            [90.0, 80.0],
            [92.0, 80.0],
            [92.0, 82.0],
            [94.0, 82.0],
            [94.0, 84.0],
            [96.0, 84.0],
            [96.0, 86.0],
            [150.0, 86.0],
        ],
        width: 6.0,
        locked: false,
    }];
    let rep = collapse_micro_stairs(&board, &mut tracks, &[], 2.5);
    assert!(rep.runs_found >= 1);
    assert!(rep.runs_collapsed >= 1);
    assert!(rep.vertices_after < rep.vertices_before);
    assert!(run_exact_drc(&board, &tracks, &[]).is_clean());
    println!(
        "[MICRO_STAIR] runs={}/{} vertices={}->{} ExactDRC=0/0/0/0",
        rep.runs_collapsed, rep.runs_found, rep.vertices_before, rep.vertices_after
    );
}

#[test]
fn test_fanout_bga_and_diff_corridor() {
    let mut pads = Vec::new();
    let mut nets = Vec::new();
    for r in 0..6 {
        for c in 0..6 {
            let id = format!("BGA_{r}_{c}");
            let net = format!("BG_{r}_{c}");
            pads.push(smd_pad(
                &id,
                &net,
                99,
                100.0 + (c as f64) * 24.0,
                100.0 + (r as f64) * 24.0,
                0,
            ));
            nets.push(EngineNet {
                name: net,
                width_mil: 5.0,
                clearance_mil: 5.0,
                pad_ids: vec![id],
                priority: 1,
                is_diff_pair: false,
                is_power: false,
            });
        }
    }
    pads.push(smd_pad("U2_P", "MIPI_P", 2, 320.0, 120.0, 0));
    pads.push(smd_pad("U2_N", "MIPI_N", 2, 320.0, 144.0, 0));
    nets.push(EngineNet {
        name: "MIPI_P".to_owned(),
        width_mil: 5.0,
        clearance_mil: 6.0,
        pad_ids: vec!["U2_P".to_owned()],
        priority: 90,
        is_diff_pair: true,
        is_power: false,
    });
    nets.push(EngineNet {
        name: "MIPI_N".to_owned(),
        width_mil: 5.0,
        clearance_mil: 6.0,
        pad_ids: vec!["U2_N".to_owned()],
        priority: 90,
        is_diff_pair: true,
        is_power: false,
    });

    let board = EngineBoardInput {
        name: "TEST_FANOUT".to_owned(),
        outline: rect(0.0, 0.0, 420.0, 320.0),
        layers: two_layer_spec(),
        rules: EngineDesignRules::default(),
        pads,
        keepouts: Vec::new(),
        pour_regions: Vec::new(),
        pour_nets: Vec::new(),
        locked_tracks: Vec::new(),
        locked_vias: Vec::new(),
        nets,
    };
    let plan = plan_board_fanout(&board, 4.0);
    assert_eq!(plan.bga_arrays.len(), 1);
    assert!(plan.bga_arrays[0].is_fine_pitch);
    assert_eq!(plan.microvias_planned, 36);
    assert_eq!(plan.diff_corridors.len(), 1);
    println!(
        "[FANOUT] bga={} (fine={}, microvias={}) diff_corridors={}",
        plan.bga_arrays.len(),
        plan.bga_arrays[0].is_fine_pitch,
        plan.microvias_planned,
        plan.diff_corridors.len()
    );
}

#[test]
fn test_all_4_pipeline_modes_observer_locks_and_determinism() {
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
    let board = EngineBoardInput {
        name: "TEST_4MODES".to_owned(),
        outline: rect(0.0, 0.0, 440.0, 320.0),
        layers: two_layer_spec(),
        rules,
        pads: vec![
            smd_pad("C1_A", "LOCKED_NET", 1, 64.0, 80.0, 0),
            smd_pad("U1_A", "LOCKED_NET", 2, 360.0, 80.0, 0),
            smd_pad("D0_A", "DATA0", 3, 64.0, 144.0, 0),
            smd_pad("D0_B", "DATA0", 4, 360.0, 144.0, 0),
            smd_pad("D1_A", "DATA1", 5, 64.0, 184.0, 0),
            smd_pad("D1_B", "DATA1", 6, 360.0, 184.0, 0),
            smd_pad("D2_A", "DATA2", 7, 64.0, 224.0, 0),
            smd_pad("D2_B", "DATA2", 8, 360.0, 224.0, 0),
            smd_pad("CROSS_A", "SIG_CROSS", 9, 200.0, 48.0, 0),
            smd_pad("CROSS_B", "SIG_CROSS", 10, 200.0, 272.0, 0),
        ],
        keepouts: Vec::new(),
        pour_regions: Vec::new(),
        pour_nets: Vec::new(),
        locked_tracks: vec![EngineTrack {
            net: "LOCKED_NET".to_owned(),
            layer: 0,
            points: vec![[64.0, 80.0], [360.0, 80.0]],
            width: 8.0,
            locked: true,
        }],
        locked_vias: vec![EngineVia {
            net: "LOCKED_NET".to_owned(),
            x: 64.0,
            y: 80.0,
            start_layer: 0,
            end_layer: 1,
            diameter: 18.0,
            drill: 10.0,
            locked: true,
        }],
        nets: vec![
            EngineNet {
                name: "LOCKED_NET".to_owned(),
                width_mil: 8.0,
                clearance_mil: 6.0,
                pad_ids: vec!["C1_A".to_owned(), "U1_A".to_owned()],
                priority: 100,
                is_diff_pair: false,
                is_power: false,
            },
            EngineNet {
                name: "DATA0".to_owned(),
                width_mil: 6.0,
                clearance_mil: 6.0,
                pad_ids: vec!["D0_A".to_owned(), "D0_B".to_owned()],
                priority: 10,
                is_diff_pair: false,
                is_power: false,
            },
            EngineNet {
                name: "DATA1".to_owned(),
                width_mil: 6.0,
                clearance_mil: 6.0,
                pad_ids: vec!["D1_A".to_owned(), "D1_B".to_owned()],
                priority: 10,
                is_diff_pair: false,
                is_power: false,
            },
            EngineNet {
                name: "DATA2".to_owned(),
                width_mil: 6.0,
                clearance_mil: 6.0,
                pad_ids: vec!["D2_A".to_owned(), "D2_B".to_owned()],
                priority: 10,
                is_diff_pair: false,
                is_power: false,
            },
            EngineNet {
                name: "SIG_CROSS".to_owned(),
                width_mil: 6.0,
                clearance_mil: 6.0,
                pad_ids: vec!["CROSS_A".to_owned(), "CROSS_B".to_owned()],
                priority: 5,
                is_diff_pair: false,
                is_power: false,
            },
        ],
    };

    for mode in [
        PipelineMode::QuickProbe,
        PipelineMode::FastDraft,
        PipelineMode::LocalFillLocked,
        PipelineMode::FullHumanlike,
    ] {
        let mut cfg = PipelineConfig::for_mode(mode);
        cfg.route_cfg.pitch_mil = 8.0;
        cfg.route_cfg.vram_limit_gb = 6;
        let mut obs = VecObserver::default();
        let res = run_pipeline(&board, &cfg, &mut obs).expect("run_pipeline");
        println!(
            "[MODE {:?}] nets={}/{} events={} manual_ok={} bus_groups={} ExactDRC={}/{}/{}/{} ms={:.1} vram_delta={:.2}MiB sha={}",
            mode,
            res.route.completed_nets,
            res.route.total_nets,
            obs.events.len(),
            res.manual_preserved,
            res.bus_iron_report.groups_found,
            res.drc.clearance_violations,
            res.drc.edge_violations,
            res.drc.dangling_count,
            res.drc.unconnected_count,
            res.route.elapsed_ms,
            (res.route.vram_free_before_bytes as f64 - res.route.vram_free_after_bytes as f64)
                / (1024.0 * 1024.0),
            &res.route.deterministic_sha256[..16]
        );
        assert!(obs.events.len() >= 5, "expected ordered RouteObserver events");
        assert_eq!(obs.events.first().unwrap().stage, "init");
        assert_eq!(obs.events.last().unwrap().stage, "done");
        assert_eq!(obs.events.last().unwrap().completion_pct, 100.0);
        assert_eq!(res.route.completed_nets, res.route.total_nets);
        assert!(res.drc.is_clean(), "mode {:?} ExactDRC not 0/0/0/0", mode);
        if mode == PipelineMode::LocalFillLocked {
            assert!(res.manual_lock.fully_connected_nets.contains(&"LOCKED_NET".to_owned()));
            assert!(res.manual_preserved, "LocalFillLocked must preserve manual copper byte-identically");
        }
        assert!(
            res.route.vram_free_after_bytes + 8 * 1024 * 1024 >= res.route.vram_free_before_bytes,
            "VRAM did not recover cleanly"
        );
    }

    // Dual-run determinism on FullHumanlike.
    let mut cfg_det = PipelineConfig::for_mode(PipelineMode::FullHumanlike);
    cfg_det.route_cfg.pitch_mil = 8.0;
    let mut obs1 = VecObserver::default();
    let mut obs2 = VecObserver::default();
    let r1 = run_pipeline(&board, &cfg_det, &mut obs1).expect("FullHumanlike run1");
    let r2 = run_pipeline(&board, &cfg_det, &mut obs2).expect("FullHumanlike run2");
    assert_eq!(
        r1.route.deterministic_sha256, r2.route.deterministic_sha256,
        "FullHumanlike dual-run SHA-256 mismatch"
    );
    println!(
        "[DETERMINISM] FullHumanlike SHA-256: {}",
        r1.route.deterministic_sha256
    );

    // Runtime DLL cleanliness check.
    for m in loaded_module_names() {
        let lower = m.to_ascii_lowercase();
        assert!(!lower.contains("python"), "Python DLL mapped: {m}");
        assert!(!lower.contains("nvrtc"), "NVRTC DLL mapped: {m}");
        assert!(!lower.contains("cupy"), "CuPy DLL mapped: {m}");
    }
}

#[test]
fn test_inner_layer_th_pad_hole_vs_locked_track_drc_and_local_fill_recovery() {
    use gpurouter_engine::sanitize_conflicting_locked_copper;

    let layers = vec![
        EngineLayerSpec { index: 0, name: "TopLayer".to_owned(), preferred_dir: PreferredDir::Horizontal },
        EngineLayerSpec { index: 1, name: "Inner1".to_owned(), preferred_dir: PreferredDir::Vertical },
        EngineLayerSpec { index: 2, name: "Inner2".to_owned(), preferred_dir: PreferredDir::Horizontal },
        EngineLayerSpec { index: 3, name: "BottomLayer".to_owned(), preferred_dir: PreferredDir::Vertical },
    ];
    let rules = EngineDesignRules {
        clearance_pad_track: 6.03,
        clearance_track_track: 6.03,
        clearance_via_track: 6.03,
        clearance_via_via: 6.03,
        clearance_hole_track: 7.0,
        clearance_hole_hole: 12.0,
        clearance_keepout: 10.0,
        clearance_copper_edge: 10.0,
        default_track_width: 7.9,
        default_via_diameter: 24.0,
        default_via_drill: 12.0,
        pitch_mil: 5.0,
    };
    let th_pad = |id: &str, net: &str, comp: u32, x: f64, y: f64| EnginePad {
        id: id.to_owned(),
        net: net.to_owned(),
        component_id: comp,
        x,
        y,
        layers: vec![0, 1, 2, 3],
        drill_diameter: 32.0,
        shape: EnginePadShape::Circle { diameter: 64.0 },
    };

    // Mirrors M6 Inner2 collision geometry:
    // - CLEAN_LOCKED has a clean pre-existing wire on TopLayer (must stay locked & preserved).
    // - AIN_REF has a pre-existing Inner2 trace chain whose middle segment passes directly
    //   through foreign through-hole pad VU_REF (both Pad-to-Track and Hole-to-Track on Inner2).
    let board = EngineBoardInput {
        name: "TEST_INNER2_LOCKED_CONFLICT".to_owned(),
        outline: rect(0.0, 0.0, 600.0, 400.0),
        layers,
        rules,
        pads: vec![
            th_pad("P_CL1", "CLEAN_LOCKED", 1, 100.0, 80.0),
            th_pad("P_CL2", "CLEAN_LOCKED", 2, 500.0, 80.0),
            th_pad("P_A1", "AIN_REF", 3, 100.0, 220.0),
            th_pad("P_A2", "AIN_REF", 4, 500.0, 220.0),
            th_pad("P_VU1", "VU_REF", 5, 300.0, 220.0),
            th_pad("P_VU2", "VU_REF", 6, 300.0, 320.0),
        ],
        keepouts: Vec::new(),
        pour_regions: Vec::new(),
        pour_nets: Vec::new(),
        locked_tracks: vec![
            EngineTrack {
                net: "CLEAN_LOCKED".to_owned(),
                layer: 0,
                points: vec![[100.0, 80.0], [500.0, 80.0]],
                width: 7.9,
                locked: true,
            },
            // Stub segment on Inner2 leading from P_A1 to the conflicting segment:
            EngineTrack {
                net: "AIN_REF".to_owned(),
                layer: 2,
                points: vec![[100.0, 220.0], [200.0, 220.0]],
                width: 7.9,
                locked: true,
            },
            // Directly shorts P_VU1 pad & drill on Inner2:
            EngineTrack {
                net: "AIN_REF".to_owned(),
                layer: 2,
                points: vec![[200.0, 220.0], [500.0, 220.0]],
                width: 7.9,
                locked: true,
            },
        ],
        locked_vias: Vec::new(),
        nets: vec![
            EngineNet {
                name: "CLEAN_LOCKED".to_owned(),
                width_mil: 7.9,
                clearance_mil: 6.03,
                pad_ids: vec!["P_CL1".to_owned(), "P_CL2".to_owned()],
                priority: 10,
                is_diff_pair: false,
                is_power: false,
            },
            EngineNet {
                name: "AIN_REF".to_owned(),
                width_mil: 7.9,
                clearance_mil: 6.03,
                pad_ids: vec!["P_A1".to_owned(), "P_A2".to_owned()],
                priority: 10,
                is_diff_pair: false,
                is_power: false,
            },
            EngineNet {
                name: "VU_REF".to_owned(),
                width_mil: 7.9,
                clearance_mil: 6.03,
                pad_ids: vec!["P_VU1".to_owned(), "P_VU2".to_owned()],
                priority: 10,
                is_diff_pair: false,
                is_power: false,
            },
        ],
    };

    // 1. ExactDRC parity: Rust run_exact_drc MUST detect BOTH Pad-to-Track and Hole-to-Track on Inner2.
    let raw_drc = run_exact_drc(&board, &[], &[]);
    assert!(
        raw_drc.clearance_violations >= 2,
        "expected >=2 Inner2 clearance violations (Pad+Hole to Track), got {}",
        raw_drc.clearance_violations
    );
    let has_pad_trk = raw_drc
        .violations
        .iter()
        .any(|v| v.layer == "Inner2" && v.sub_type == "Pad to Track");
    let has_hole_trk = raw_drc
        .violations
        .iter()
        .any(|v| v.layer == "Inner2" && v.sub_type == "Hole to Track");
    assert!(has_pad_trk, "missing Inner2 Pad to Track violation: {:?}", raw_drc.violations);
    assert!(has_hole_trk, "missing Inner2 Hole to Track violation: {:?}", raw_drc.violations);

    // 2. Sanitizer evicts the conflicting Inner2 chain (2 segments) while keeping CLEAN_LOCKED intact.
    let (sanitized, evicted_t, evicted_v) = sanitize_conflicting_locked_copper(&board);
    assert_eq!(evicted_t, 2, "expected conflicting segment + attached stub peeled");
    assert_eq!(evicted_v, 0);
    assert_eq!(sanitized.locked_tracks.len(), 1);
    assert_eq!(sanitized.locked_tracks[0].net, "CLEAN_LOCKED");

    // 3. LocalFillLocked pipeline re-routes AIN_REF & VU_REF cleanly around P_VU1 with 0/0/0/0 ExactDRC
    //    and preserves CLEAN_LOCKED byte-for-geometry.
    let mut cfg = PipelineConfig::for_mode(PipelineMode::LocalFillLocked);
    cfg.route_cfg.pitch_mil = 5.0;
    cfg.route_cfg.vram_limit_gb = 6;
    let mut obs = VecObserver::default();
    let res = run_pipeline(&board, &cfg, &mut obs).expect("LocalFillLocked pipeline");
    assert!(res.manual_preserved, "clean locked copper must be preserved");
    assert_eq!(res.manual_lock.evicted_conflicting_tracks, 2);
    assert_eq!(res.route.preserved_locked_tracks.len(), 1);
    assert_eq!(res.route.preserved_locked_tracks[0].net, "CLEAN_LOCKED");
    assert_eq!(res.route.completed_nets, res.route.total_nets);
    assert!(
        res.drc.is_clean(),
        "expected clean ExactDRC after LocalFillLocked recovery, got {}/{}/{}/{} {:?}",
        res.drc.clearance_violations,
        res.drc.edge_violations,
        res.drc.dangling_count,
        res.drc.unconnected_count,
        res.drc.violations
    );
}

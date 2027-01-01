// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Real `gpurouter-core` <-> `gpurouter-engine` board adapter.
//!
//! Converts Specctra `.dsn` and EasyEDA Pro `board.json` files into
//! `EngineBoardInput` (preserving coordinate origins, arbitrary pad shapes,
//! drills, keepouts, locked tracks/vias, and clearance rules), selects a
//! VRAM-budget-adaptive grid pitch, and exports routed results back to
//! Specctra `.ses` (exact via diameters/spans) or EasyEDA JSON.

use std::path::Path;

use gpurouter_core::{
    export_ses_exact_via, load_dsn, load_easyeda_json, Board, Keepout, Pad, RouteResult, Shape,
    TrackSeg, ViaInst,
};
use gpurouter_engine::{
    EngineBoardInput, EngineDesignRules, EngineKeepout, EngineLayerSpec, EngineNet, EnginePad,
    EnginePadShape, EnginePourRegion, EngineRouteResult, EngineTrack, EngineVia, PipelineMode,
    PreferredDir,
};

/// Bundle holding both the canonical `gpurouter-core` board and its engine view.
pub struct LoadedBoard {
    pub core: Board,
    pub engine: EngineBoardInput,
    pub pitch_mil: f64,
}

/// Abstract board loader interface supporting both built-in smoke boards and real files.
pub trait BoardSource: Send + Sync {
    fn load_board(&self, board_ref: &str) -> Result<EngineBoardInput, String>;

    fn load_full(
        &self,
        board_ref: &str,
        vram_limit_gb: u32,
        mode: PipelineMode,
        explicit_pitch_mil: Option<f64>,
    ) -> Result<LoadedBoard, String> {
        match board_ref.trim().to_ascii_lowercase().as_str() {
            "" | "selftest_demo" | "smoke" | "demo" => {
                let engine = build_selftest_board();
                let pitch = explicit_pitch_mil.unwrap_or(engine.rules.pitch_mil);
                let mut core = Board::new(&engine.name);
                core.outline = gpurouter_core::Outline::from_rect(0.0, 0.0, 440.0, 320.0);
                core.layers = gpurouter_core::build_standard_stackup(2).unwrap_or_default();
                core.rules.track_width_default = engine.rules.default_track_width;
                core.rules.via_diameter_default = engine.rules.default_via_diameter;
                core.rules.via_drill_default = engine.rules.default_via_drill;
                Ok(LoadedBoard {
                    core,
                    engine,
                    pitch_mil: pitch,
                })
            }
            _ => {
                let path = Path::new(board_ref.trim());
                let keep_wiring = matches!(mode, PipelineMode::LocalFillLocked);
                load_board_from_path_opts(path, vram_limit_gb, mode, explicit_pitch_mil, keep_wiring)
            }
        }
    }
}

/// Default board resolver backed by `gpurouter-core` plus `"selftest_demo"`.
#[derive(Default)]
pub struct BuiltinBoardSource;

impl BoardSource for BuiltinBoardSource {
    fn load_board(&self, board_ref: &str) -> Result<EngineBoardInput, String> {
        Ok(self
            .load_full(board_ref, 6, PipelineMode::FullHumanlike, None)?
            .engine)
    }
}

/// Load a real `.dsn` or EasyEDA `.json` file via `gpurouter-core`.
pub fn load_core_board_file(path: &Path) -> Result<Board, String> {
    load_core_board_file_opts(path, false)
}

/// Load a real `.dsn` or EasyEDA `.json` file, optionally preserving pre-existing wiring as locked copper.
pub fn load_core_board_file_opts(path: &Path, keep_existing_wiring: bool) -> Result<Board, String> {
    if !path.is_file() {
        return Err(format!("board file not found: {}", path.display()));
    }
    let path_str = path.to_string_lossy();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "dsn" => load_dsn(&path_str, keep_existing_wiring),
        "json" => load_easyeda_json(&path_str, keep_existing_wiring, false),
        other => Err(format!(
            "unsupported board format '.{other}' (expected .dsn or .json)"
        )),
    }
}

/// Load a real `.dsn`/`.json` board and convert to `EngineBoardInput` with adaptive pitch.
pub fn load_board_from_path(
    path: &Path,
    vram_limit_gb: u32,
    mode: PipelineMode,
    explicit_pitch_mil: Option<f64>,
) -> Result<LoadedBoard, String> {
    let keep_wiring = matches!(mode, PipelineMode::LocalFillLocked);
    load_board_from_path_opts(path, vram_limit_gb, mode, explicit_pitch_mil, keep_wiring)
}

/// Load a real `.dsn`/`.json` board with explicit `keep_existing_wiring` control.
pub fn load_board_from_path_opts(
    path: &Path,
    vram_limit_gb: u32,
    mode: PipelineMode,
    explicit_pitch_mil: Option<f64>,
    keep_existing_wiring: bool,
) -> Result<LoadedBoard, String> {
    let core = load_core_board_file_opts(path, keep_existing_wiring)?;
    let pitch = match explicit_pitch_mil {
        Some(p) if p >= 1.0 && p.is_finite() => p,
        _ => adaptive_pitch_mil(&core, vram_limit_gb, mode),
    };
    let engine = core_to_engine_board(&core, pitch);
    Ok(LoadedBoard {
        core,
        engine,
        pitch_mil: pitch,
    })
}

/// Pick a fine grid pitch in mils that keeps VRAM well inside the user's `1..=124` GB cap
/// while preserving narrow pin-escape corridors (fast due to ROI-windowed GPU wavefront).
pub fn adaptive_pitch_mil(board: &Board, vram_limit_gb: u32, mode: PipelineMode) -> f64 {
    let b = board.bounds();
    let w = b.width().max(10.0);
    let h = b.height().max(10.0);
    let nl = board.num_layers().max(1) as f64;
    let clamped_gb = vram_limit_gb.clamp(1, 124) as f64;
    // Budget resident engine tensors conservatively (~25 B/cell target <= 25% of user cap).
    let target_cells = ((clamped_gb * 1024.0 * 1024.0 * 1024.0 * 0.25) / 25.0).min(20_000_000.0);
    let fine_pitch_board =
        board.rules.clearance_pad_track <= 4.5 || board.rules.track_width_min <= 4.5;

    match mode {
        PipelineMode::QuickProbe => {
            let max_cells = target_cells.min(4_000_000.0);
            for &p in &[6.0, 8.0, 10.0, 12.0, 16.0] {
                let cells = (w / p + 1.0) * (h / p + 1.0) * nl;
                if cells <= max_cells {
                    return p;
                }
            }
            16.0
        }
        PipelineMode::FastDraft => {
            let max_cells = target_cells.min(6_000_000.0);
            for &p in &[5.0, 6.0, 8.0, 10.0, 12.0] {
                let cells = (w / p + 1.0) * (h / p + 1.0) * nl;
                if cells <= max_cells {
                    return p;
                }
            }
            12.0
        }
        PipelineMode::FullHumanlike | PipelineMode::LocalFillLocked => {
            if fine_pitch_board {
                // 6L–8L HDI boards (e.g. M3 6L, M4 8L) get 2.0–2.5 mil fine grid (< 13.5M cells,
                // ~245–320 MiB VRAM, well inside the default 6 GB cap) so fine-pitch BGA/USB
                // escape corridors stay open without grid quantization pinching.
                let fine_cap = if nl >= 6.0 {
                    target_cells.min(13_500_000.0)
                } else {
                    target_cells.min(4_500_000.0)
                };
                let cands: &[f64] = if nl >= 6.0 {
                    &[2.0, 2.5, 3.0, 4.0]
                } else {
                    &[2.5, 3.0, 4.0]
                };
                for &p in cands {
                    let cells = (w / p + 1.0) * (h / p + 1.0) * nl;
                    if cells <= fine_cap {
                        return p;
                    }
                }
            }
            let max_cells = target_cells.min(12_000_000.0);
            for &p in &[5.0, 6.0, 8.0, 10.0, 12.0] {
                let cells = (w / p + 1.0) * (h / p + 1.0) * nl;
                if cells <= max_cells {
                    return p;
                }
            }
            12.0
        }
    }
}

fn shape_to_polygon(shape: &Shape) -> Vec<[f64; 2]> {
    match shape {
        Shape::Polygon { pts } => pts.iter().map(|&(x, y)| [x, y]).collect(),
        Shape::Rect { x1, y1, x2, y2 } => vec![[*x1, *y1], [*x2, *y1], [*x2, *y2], [*x1, *y2]],
        Shape::Circle { cx, cy, radius } => {
            let r = (*radius).max(0.1);
            (0..16)
                .map(|i| {
                    let a = 2.0 * std::f64::consts::PI * (i as f64) / 16.0;
                    [cx + r * a.cos(), cy + r * a.sin()]
                })
                .collect()
        }
        Shape::Path { .. } => {
            let bb = shape.bounding_box();
            vec![[bb.x0, bb.y0], [bb.x1, bb.y0], [bb.x1, bb.y1], [bb.x0, bb.y1]]
        }
    }
}

fn pad_to_engine(pad: &Pad) -> EnginePad {
    let shape = match &pad.shape {
        Shape::Circle { radius, .. } => EnginePadShape::Circle {
            diameter: (*radius * 2.0).max(1.0),
        },
        Shape::Rect { x1, y1, x2, y2 } => EnginePadShape::Rect {
            width: (x2 - x1).abs().max(1.0),
            height: (y2 - y1).abs().max(1.0),
            rotation_deg: 0.0,
        },
        Shape::Polygon { pts } if pts.len() >= 3 => EnginePadShape::Polygon {
            ring: pts.iter().map(|&(x, y)| [x, y]).collect(),
        },
        other => {
            let bb = other.bounding_box();
            EnginePadShape::Rect {
                width: bb.width().max(1.0),
                height: bb.height().max(1.0),
                rotation_deg: 0.0,
            }
        }
    };
    let comp_id = pad
        .component
        .bytes()
        .fold(2166136261u32, |h, b| (h ^ (b as u32)).wrapping_mul(16777619));
    EnginePad {
        id: format!("P{}", pad.pad_id),
        net: pad.net.clone(),
        component_id: comp_id,
        x: pad.x,
        y: pad.y,
        layers: pad.layers.clone(),
        drill_diameter: pad.drill_diameter.max(0.0),
        shape,
    }
}

fn keepout_to_engine(idx: usize, ko: &Keepout) -> EngineKeepout {
    EngineKeepout {
        id: format!("KO_{idx}"),
        net: if ko.net.is_empty() {
            None
        } else {
            Some(ko.net.clone())
        },
        layers: ko.layers.clone(),
        polygon: shape_to_polygon(&ko.shape),
    }
}

/// Convert canonical `gpurouter-core::Board` into `gpurouter-engine::EngineBoardInput`.
pub fn core_to_engine_board(core: &Board, pitch_mil: f64) -> EngineBoardInput {
    let nl = core.num_layers().max(1);
    let layers: Vec<EngineLayerSpec> = core
        .layers
        .iter()
        .enumerate()
        .map(|(i, l)| EngineLayerSpec {
            index: i,
            name: l.name.clone(),
            preferred_dir: if i % 2 == 0 {
                PreferredDir::Horizontal
            } else {
                PreferredDir::Vertical
            },
        })
        .collect();

    let outline: Vec<[f64; 2]> = if core.outline.pts.len() >= 3 {
        core.outline.pts.iter().map(|&(x, y)| [x, y]).collect()
    } else {
        let bb = core.bounds();
        vec![[bb.x0, bb.y0], [bb.x1, bb.y0], [bb.x1, bb.y1], [bb.x0, bb.y1]]
    };

    let r = &core.rules;
    let rules = EngineDesignRules {
        clearance_pad_track: r.clearance_pad_track,
        clearance_track_track: r.clearance_track_track,
        clearance_via_track: r.clearance_via_track,
        clearance_via_via: r.clearance_via_via,
        clearance_hole_track: r.clearance_hole_track,
        clearance_hole_hole: r.clearance_hole_hole,
        clearance_keepout: r.clearance_keepout,
        clearance_copper_edge: r.clearance_copper_edge,
        default_track_width: r.track_width_default.max(1.0),
        default_via_diameter: r.via_diameter_default.max(2.0),
        default_via_drill: r.via_drill_default.max(1.0),
        pitch_mil: pitch_mil.max(1.0),
    };

    let pads: Vec<EnginePad> = core.pads.iter().map(pad_to_engine).collect();
    let keepouts: Vec<EngineKeepout> = core
        .keepouts
        .iter()
        .enumerate()
        .map(|(i, ko)| keepout_to_engine(i, ko))
        .collect();

    let locked_tracks: Vec<EngineTrack> = core
        .fixed_tracks
        .iter()
        .map(|t| EngineTrack {
            net: t.net.clone(),
            layer: t.layer,
            points: t.pts.iter().map(|&(x, y)| [x, y]).collect(),
            width: t.width,
            locked: true,
        })
        .collect();

    let locked_vias: Vec<EngineVia> = core
        .fixed_vias
        .iter()
        .map(|v| {
            let (lo, hi) = v.normalized_span(nl);
            EngineVia {
                net: v.net.clone(),
                x: v.x,
                y: v.y,
                start_layer: lo,
                end_layer: hi,
                diameter: v.diameter,
                drill: v.drill,
                locked: true,
            }
        })
        .collect();

    let fine_pitch_board = r.clearance_pad_track <= 4.5 && r.track_width_min < r.track_width_default;
    let hdi_6l_plus = nl >= 6 && r.clearance_pad_track <= 4.5;
    let sig_init_w = if hdi_6l_plus {
        // 6L–8L HDI boards (M3/M4): 3.6–4.0 mil signal neckdown opens fine-pitch BGA/USB channels.
        r.track_width_min.clamp(3.6, 4.0)
    } else if fine_pitch_board {
        // Fine-clearance BGA/FPC boards (e.g. 25.6 mil BGA with 11.8 mil pad & 4.05 mil clear)
        // need <= 4.0–4.5 mil traces to open straight escape corridors between adjacent balls.
        4.0_f64.max(r.track_width_min.min(4.0))
    } else {
        rules.default_track_width
    };
    let pwr_init_w = if hdi_6l_plus || fine_pitch_board {
        r.track_width_default.min(6.0).max(sig_init_w)
    } else {
        rules.default_track_width
    };

    let pour_regions: Vec<EnginePourRegion> = core
        .pour_regions
        .iter()
        .filter_map(|pr| {
            if pr.layer >= nl {
                return None;
            }
            let polygon = shape_to_polygon(&pr.shape);
            if polygon.len() < 3 {
                return None;
            }
            Some(EnginePourRegion {
                net: pr.net.clone(),
                layer: pr.layer,
                polygon,
                area_mil2: pr.area_mil2,
                coverage_ratio: pr.coverage_ratio,
            })
        })
        .collect();
    let pour_nets = core.pour_nets.clone();

    let mut nets: Vec<EngineNet> = Vec::with_capacity(core.nets.len());
    for (name, pids) in &core.nets {
        if name.is_empty() || pids.len() < 2 {
            continue;
        }
        let up = name.to_ascii_uppercase();
        let is_power = ["VCC", "VDD", "VIN", "GND", "VSS", "AVDD", "DVDD", "+3V3", "+5V", "+12V"]
            .iter()
            .any(|k| up.contains(k));
        let is_diff = core
            .diff_pairs
            .iter()
            .any(|dp| dp.net_p == *name || dp.net_n == *name);
        let pad_ids: Vec<String> = pids.iter().map(|pid| format!("P{pid}")).collect();
        nets.push(EngineNet {
            name: name.clone(),
            width_mil: if is_power { pwr_init_w } else { sig_init_w },
            clearance_mil: rules.clearance_track_track,
            pad_ids,
            priority: if is_diff { 90 } else if is_power { 80 } else { 10 },
            is_diff_pair: is_diff,
            is_power,
        });
    }

    EngineBoardInput {
        name: core.name.clone(),
        outline,
        layers,
        rules,
        pads,
        keepouts,
        pour_regions,
        pour_nets,
        locked_tracks,
        locked_vias,
        nets,
    }
}

/// Convert `gpurouter-engine` tracks/vias back to `gpurouter-core::RouteResult`.
pub fn engine_to_core_result(core: &Board, res: &EngineRouteResult) -> RouteResult {
    let base_via = if core.rules.via_padstack_default.is_empty() {
        "via0".to_string()
    } else {
        core.rules.via_padstack_default.clone()
    };
    let tracks = res
        .tracks
        .iter()
        .filter(|t| t.points.len() >= 2)
        .map(|t| TrackSeg {
            net: t.net.clone(),
            layer: t.layer,
            pts: t.points.iter().map(|p| (p[0], p[1])).collect(),
            width: t.width,
            locked: t.locked,
            source_tag: if t.locked { "fixed" } else { "routed" }.to_string(),
        })
        .collect();
    let vias = res
        .vias
        .iter()
        .map(|v| ViaInst {
            net: v.net.clone(),
            x: v.x,
            y: v.y,
            diameter: v.diameter,
            drill: v.drill,
            start_layer: v.start_layer.min(v.end_layer),
            end_layer: v.start_layer.max(v.end_layer) as i32,
            padstack: base_via.clone(),
            locked: v.locked,
            source_tag: if v.locked { "fixed" } else { "routed" }.to_string(),
        })
        .collect();
    RouteResult {
        board_name: core.name.clone(),
        tracks,
        vias,
    }
}

/// Export routed result to Specctra `.ses` (exact via padstack names).
///
/// When `res.locked_copper_sanitized` is true and `include_fixed` is requested,
/// exports the sanitized `res.preserved_locked_tracks` / `res.preserved_locked_vias`
/// together with newly routed copper (never re-injecting evicted short-circuiting
/// pre-existing wires from `core.fixed_tracks`).
pub fn write_routed_ses(
    out_path: &Path,
    core: &Board,
    res: &EngineRouteResult,
    include_fixed: bool,
) -> Result<gpurouter_core::SesStats, String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create output directory {}: {e}", parent.display()))?;
        }
    }
    if include_fixed && res.locked_copper_sanitized {
        let mut combined = res.clone();
        let mut merged_tracks = res.preserved_locked_tracks.clone();
        merged_tracks.extend(res.tracks.iter().cloned());
        let mut merged_vias = res.preserved_locked_vias.clone();
        merged_vias.extend(res.vias.iter().cloned());
        combined.tracks = merged_tracks;
        combined.vias = merged_vias;
        let core_res = engine_to_core_result(core, &combined);
        return export_ses_exact_via(&out_path.to_string_lossy(), core, &core_res, false);
    }
    let core_res = engine_to_core_result(core, res);
    export_ses_exact_via(&out_path.to_string_lossy(), core, &core_res, include_fixed)
}

/// Deterministic 2-layer verification board with 3 bus nets, 1 crossing net,
/// and 1 pre-routed locked net (`ExactDRC 0/0/0/0` across all 4 pipeline modes).
pub fn build_selftest_board() -> EngineBoardInput {
    let rect = |x0: f64, y0: f64, x1: f64, y1: f64| vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
    let smd = |id: &str, net: &str, comp: u32, x: f64, y: f64, layer: usize| EnginePad {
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
    };

    EngineBoardInput {
        name: "GPUROUTER_V3_SMOKE".to_owned(),
        outline: rect(0.0, 0.0, 440.0, 320.0),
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
        rules: EngineDesignRules {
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
        },
        pads: vec![
            smd("C1_A", "LOCKED_NET", 1, 64.0, 80.0, 0),
            smd("U1_A", "LOCKED_NET", 2, 360.0, 80.0, 0),
            smd("D0_A", "DATA0", 3, 64.0, 144.0, 0),
            smd("D0_B", "DATA0", 4, 360.0, 144.0, 0),
            smd("D1_A", "DATA1", 5, 64.0, 184.0, 0),
            smd("D1_B", "DATA1", 6, 360.0, 184.0, 0),
            smd("D2_A", "DATA2", 7, 64.0, 224.0, 0),
            smd("D2_B", "DATA2", 8, 360.0, 224.0, 0),
            smd("CROSS_A", "SIG_CROSS", 9, 200.0, 48.0, 0),
            smd("CROSS_B", "SIG_CROSS", 10, 200.0, 272.0, 0),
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
    }
}

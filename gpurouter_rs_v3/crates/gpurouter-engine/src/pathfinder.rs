// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Negotiated-congestion PathFinder orchestrator driving `GpuWavefrontSolver`.
//!
//! Features:
//! - Deterministic Prim MST decomposition for multi-pin nets
//! - Multi-source subtree routing (seeds all previously routed copper of the same net)
//! - Present/history congestion escalation & rip-up / reroute
//! - GPU disk-dilation demand stamping (`fd_disk_or_bits` / `fd_scatter_i16_const`)
//! - In-process `gpurouter-drc` ExactDRC feedback loop accepting only clean routes
//! - Post-route collinear merge, staircase cleanup, and redundant via reduction

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use crate::batch_plan::{plan_batches, BatchTaskSpec};
use crate::drc_referee::{analyze_net_connectivity, legalize_zero_drc, run_exact_drc};
use crate::fanout::{generate_stage1_fanout_with_existing, Stage1Fanout};
use crate::plane_access::{
    compute_connectivity_summary, plan_plane_access, should_activate_plane_access, PlaneAccessPlan,
};
use crate::post_smooth::{collapse_collinear, smooth_route};
use crate::sha256::route_fingerprint;
use crate::static_field::{DiskOffsets, StaticField};
use crate::types::{
    EngineBoardInput, EnginePad, EngineRouteConfig, EngineRouteResult, EngineTrack, EngineVia,
    WavefrontKernelMode,
};
use crate::EngineError;
use crate::wavefront_gpu::{GpuWavefrontSolver, LatticePath};

#[derive(Debug, Clone)]
struct ConnTask {
    net_idx: usize,
    net_name: String,
    width: f64,
    clearance: f64,
    src_pad_id: String,
    dst_pad_id: String,
}

#[derive(Debug, Clone)]
struct RoutedTask {
    tracks: Vec<EngineTrack>,
    vias: Vec<EngineVia>,
    /// Centerline cells `(layer, gx, gy)` for multi-source subtree seeding.
    center_cells: Vec<(usize, i32, i32)>,
    /// Clearance-inflated halo cells `(layer, gx, gy)` stamped into `demand_trk`.
    track_halo_cells: Vec<(usize, i32, i32)>,
    /// Via-to-track halo cells `(gx, gy)` stamped across all layers into `demand_trk`.
    via_trk_halo: Vec<(i32, i32)>,
    /// Via-to-via halo cells `(gx, gy)` stamped into `demand_via`.
    via_via_halo: Vec<(i32, i32)>,
    /// Track-to-via halo cells `(gx, gy)` stamped into `demand_via` so foreign vias never drop onto tracks.
    trk_via_halo: Vec<(i32, i32)>,
    /// Drill cells `(gx, gy)` stamped into `demand_drl`.
    via_drl_halo: Vec<(i32, i32)>,
}

/// Deterministic Prim MST edge list matching `_mst_edges_for_anchors` tie-breaking.
fn mst_edges(pads: &[&EnginePad]) -> Vec<(usize, usize)> {
    let n = pads.len();
    if n < 2 {
        return Vec::new();
    }
    let mut used = vec![false; n];
    used[0] = true;
    let mut out = Vec::with_capacity(n - 1);
    for _ in 0..(n - 1) {
        let mut best: Option<(i64, &str, &str, usize, usize)> = None;
        for i in 0..n {
            if !used[i] {
                continue;
            }
            for j in 0..n {
                if used[j] {
                    continue;
                }
                let d = (pads[i].x - pads[j].x).hypot(pads[i].y - pads[j].y);
                let cand = (
                    (d * 10000.0).round() as i64,
                    pads[i].id.as_str(),
                    pads[j].id.as_str(),
                    i,
                    j,
                );
                if best.is_none() || cand < best.unwrap() {
                    best = Some(cand);
                }
            }
        }
        let Some((_, _, _, bi, bj)) = best else {
            break;
        };
        used[bj] = true;
        out.push((bi, bj));
    }
    out
}

fn lattice_path_to_primitives(
    net_name: &str,
    path: &LatticePath,
    start_exact: Option<[f64; 2]>,
    end_exact: [f64; 2],
    sfield: &StaticField,
    width: f64,
    via_dia: f64,
    via_drill: f64,
) -> (Vec<EngineTrack>, Vec<EngineVia>) {
    let mut tracks = Vec::new();
    let mut vias = Vec::new();
    if path.steps.is_empty() {
        return (tracks, vias);
    }

    let (mut cur_l, gx0, gy0) = path.steps[0];
    let first_xy = sfield.grid_to_xy(gx0, gy0);
    let mut cur_pts = Vec::new();
    if let Some(sxy) = start_exact {
        cur_pts.push(sxy);
        if (first_xy[0] - sxy[0]).hypot(first_xy[1] - sxy[1]) > 1e-4 {
            cur_pts.push(first_xy);
        }
    } else {
        cur_pts.push(first_xy);
    }

    for &(step_l, gx, gy) in &path.steps[1..] {
        let xy = sfield.grid_to_xy(gx, gy);
        if step_l != cur_l {
            if cur_pts.len() >= 2 {
                let merged = collapse_collinear(&cur_pts, 1e-4);
                if merged.len() >= 2 {
                    tracks.push(EngineTrack {
                        net: net_name.to_owned(),
                        layer: cur_l,
                        points: merged,
                        width,
                        locked: false,
                    });
                }
            }
            vias.push(EngineVia {
                net: net_name.to_owned(),
                x: xy[0],
                y: xy[1],
                start_layer: cur_l.min(step_l),
                end_layer: cur_l.max(step_l),
                diameter: via_dia,
                drill: via_drill,
                locked: false,
            });
            cur_l = step_l;
            cur_pts = vec![xy];
        } else {
            cur_pts.push(xy);
        }
    }

    if (end_exact[0] - cur_pts.last().unwrap()[0]).hypot(end_exact[1] - cur_pts.last().unwrap()[1])
        > 1e-4
    {
        cur_pts.push(end_exact);
    }
    if cur_pts.len() >= 2 {
        let merged = collapse_collinear(&cur_pts, 1e-4);
        if merged.len() >= 2 {
            tracks.push(EngineTrack {
                net: net_name.to_owned(),
                layer: cur_l,
                points: merged,
                width,
                locked: false,
            });
        }
    }
    (tracks, vias)
}

type BucketKey = (i32, i32, i32);

/// Resident global static obstacle bucket for one `(width, clr_pad, clr_trk)` tuple.
///
/// `base_neck` and `base_via` store exact reference counts (`# of distinct nets blocking cell`).
/// Switching between nets on the GPU requires only O(net_pads) `fd_scatter_i16_const`
/// increments (`+1` restore previous net) and decrements (`-1` clear current net),
/// eliminating multi-megabyte full-board PCIe HtoD copies on every net switch while
/// remaining mathematically bit-identical to full per-net mask construction.
struct ResidentStaticBucket {
    base_neck: Vec<i16>,
    base_via: Vec<i16>,
    net_neck: Vec<Vec<Vec<(i32, i32)>>>,
    net_via: Vec<Vec<(i32, i32)>>,
    net_term_open: Vec<Vec<(usize, i32, i32)>>,
    net_via_open: Vec<Vec<(i32, i32)>>,
}

/// Manages resident GPU static obstacle buckets and incremental `fd_scatter` net switching.
struct ResidentStaticManager {
    via_cells: Vec<Vec<(i32, i32)>>,
    hole_cells: Vec<Vec<(i32, i32)>>,
    locked_via_cells: Vec<Vec<(i32, i32)>>,
    buckets: HashMap<BucketKey, ResidentStaticBucket>,
    active_bucket: Option<BucketKey>,
    active_net: Option<usize>,
}

impl ResidentStaticManager {
    fn new(board: &EngineBoardInput, sfield: &StaticField) -> Self {
        let r = &board.rules;
        let chord_margin = 0.35 * sfield.pitch;
        let pad_inflate_via = (0.5 * r.default_via_diameter + r.clearance_pad_track)
            .max(0.5 * r.default_via_drill + r.clearance_hole_track)
            + chord_margin;
        let hole_inflate_trk = 0.5 * r.default_track_width + r.clearance_hole_track + chord_margin;

        let mut via_cells = Vec::with_capacity(board.pads.len());
        let mut hole_cells = Vec::with_capacity(board.pads.len());
        for pad in &board.pads {
            let ring = pad.copper_ring();
            via_cells.push(sfield.inflated_poly_cells(&ring, pad_inflate_via));
            if pad.drill_diameter > 0.0 {
                hole_cells.push(sfield.inflated_circle_cells(
                    pad.x,
                    pad.y,
                    0.5 * pad.drill_diameter + hole_inflate_trk,
                ));
            } else {
                hole_cells.push(Vec::new());
            }
        }

        let mut locked_via_cells = Vec::with_capacity(board.locked_tracks.len());
        for trk in &board.locked_tracks {
            if trk.layer >= sfield.nl {
                locked_via_cells.push(Vec::new());
                continue;
            }
            let center = sfield.rasterize_track_cells(&trk.points);
            let via_r = (0.5 * trk.width + 0.5 * r.default_via_diameter + r.clearance_via_track)
                .max(0.5 * trk.width + 0.5 * r.default_via_drill + r.clearance_hole_track)
                + chord_margin;
            let disk_v = DiskOffsets::for_radius_cells(via_r / sfield.pitch);
            let mut vc = Vec::new();
            for &(sx, sy) in &center {
                for (&oy, &ox) in disk_v.oy.iter().zip(disk_v.ox.iter()) {
                    let tx = sx + ox;
                    let ty = sy + oy;
                    if tx >= 0 && tx < sfield.nx as i32 && ty >= 0 && ty < sfield.ny as i32 {
                        vc.push((tx, ty));
                    }
                }
            }
            vc.sort_unstable();
            vc.dedup();
            locked_via_cells.push(vc);
        }

        Self {
            via_cells,
            hole_cells,
            locked_via_cells,
            buckets: HashMap::new(),
            active_bucket: None,
            active_net: None,
        }
    }

    fn bucket_key_for(board: &EngineBoardInput, trk_w: f64, net_clr: f64) -> BucketKey {
        let r = &board.rules;
        let clr_pad = if net_clr > 0.0 {
            net_clr.max(r.clearance_pad_track)
        } else {
            r.clearance_pad_track
        };
        let clr_trk = if net_clr > 0.0 {
            net_clr.max(r.clearance_track_track)
        } else {
            r.clearance_track_track
        };
        (
            (trk_w * 10.0).round() as i32,
            (clr_pad * 10.0).round() as i32,
            (clr_trk * 10.0).round() as i32,
        )
    }

    fn ensure_bucket(
        &mut self,
        board: &EngineBoardInput,
        sfield: &StaticField,
        fanout: &Stage1Fanout,
        plane_plan: &PlaneAccessPlan,
        key: BucketKey,
    ) {
        if self.buckets.contains_key(&key) {
            return;
        }
        let nl = sfield.nl;
        let ny = sfield.ny;
        let nx = sfield.nx;
        let plane = ny * nx;
        let total = nl * plane;
        let r = &board.rules;
        let trk_w = (key.0 as f64) / 10.0;
        let clr_pad = (key.1 as f64) / 10.0;
        let clr_trk = (key.2 as f64) / 10.0;
        let clr_via_trk = clr_trk.max(r.clearance_via_track);
        let chord_margin = if sfield.pitch <= 3.0 {
            0.20 * sfield.pitch
        } else {
            0.35 * sfield.pitch
        };
        let pad_inflate_trk = 0.5 * trk_w + clr_pad + chord_margin;
        let via_chord_margin = 0.35 * sfield.pitch;
        let fanout_chord_margin = 0.25 * sfield.pitch;

        let n_nets = board.nets.len();
        let net_idx_by_name: HashMap<&str, usize> = board
            .nets
            .iter()
            .enumerate()
            .map(|(i, n)| (n.name.as_str(), i))
            .collect();

        // Accumulate per-net obstacle cells (bucket `n_nets` holds obstacles belonging to
        // unconnected / non-routed nets that are NEVER subtracted by any routed net).
        let mut per_net_neck: Vec<Vec<Vec<(i32, i32)>>> =
            (0..=n_nets).map(|_| (0..nl).map(|_| Vec::new()).collect()).collect();
        let mut per_net_via: Vec<Vec<(i32, i32)>> = (0..=n_nets).map(|_| Vec::new()).collect();

        // 1. All pads (copper + drill barrels)
        for (pi, pad) in board.pads.iter().enumerate() {
            let slot = net_idx_by_name.get(pad.net.as_str()).copied().unwrap_or(n_nets);
            let ring = pad.copper_ring();
            let tc = sfield.inflated_poly_cells(&ring, pad_inflate_trk);
            for &li in &pad.layers {
                if li < nl {
                    per_net_neck[slot][li].extend_from_slice(&tc);
                }
            }
            per_net_via[slot].extend_from_slice(&self.via_cells[pi]);
            if !self.hole_cells[pi].is_empty() {
                for li in 0..nl {
                    per_net_neck[slot][li].extend_from_slice(&self.hole_cells[pi]);
                }
            }
        }

        // 2. All locked tracks
        for (ti, trk) in board.locked_tracks.iter().enumerate() {
            if trk.layer >= nl {
                continue;
            }
            let slot = net_idx_by_name.get(trk.net.as_str()).copied().unwrap_or(n_nets);
            let center = sfield.rasterize_track_cells(&trk.points);
            let disk_t = DiskOffsets::for_radius_cells(
                (0.5 * trk.width + 0.5 * trk_w + clr_trk + chord_margin) / sfield.pitch,
            );
            for &(sx, sy) in &center {
                for (&oy, &ox) in disk_t.oy.iter().zip(disk_t.ox.iter()) {
                    let tx = sx + ox;
                    let ty = sy + oy;
                    if tx >= 0 && tx < nx as i32 && ty >= 0 && ty < ny as i32 {
                        per_net_neck[slot][trk.layer].push((tx, ty));
                    }
                }
            }
            per_net_via[slot].extend_from_slice(&self.locked_via_cells[ti]);
        }

        // 3. All static vias (locked + plane_access + Stage-1 fanout)
        for via in board
            .locked_vias
            .iter()
            .chain(plane_plan.vias.iter())
            .chain(fanout.vias.iter())
        {
            let slot = net_idx_by_name.get(via.net.as_str()).copied().unwrap_or(n_nets);
            let eff_r_trk = (0.5 * via.diameter + 0.5 * trk_w + clr_via_trk + via_chord_margin)
                .max(0.5 * via.drill + 0.5 * trk_w + r.clearance_hole_track + via_chord_margin);
            let c_t = sfield.inflated_circle_cells(via.x, via.y, eff_r_trk);
            let lo = via.start_layer.min(via.end_layer);
            let hi = via.start_layer.max(via.end_layer).min(nl - 1);
            for li in lo..=hi {
                per_net_neck[slot][li].extend_from_slice(&c_t);
            }
            let eff_r_via = (0.5 * via.diameter + 0.5 * r.default_via_diameter + r.clearance_via_via)
                .max(0.5 * via.drill + 0.5 * r.default_via_drill + r.clearance_hole_hole)
                + via_chord_margin;
            let c_v = sfield.inflated_circle_cells(via.x, via.y, eff_r_via);
            per_net_via[slot].extend_from_slice(&c_v);
        }

        // 4. All plane_access + Stage-1 fanout stubs
        for trk in plane_plan.tracks.iter().chain(fanout.tracks.iter()) {
            if trk.layer >= nl {
                continue;
            }
            let slot = net_idx_by_name.get(trk.net.as_str()).copied().unwrap_or(n_nets);
            let center = sfield.rasterize_track_cells(&trk.points);
            let disk_t = DiskOffsets::for_radius_cells(
                (0.5 * trk.width + 0.5 * trk_w + clr_trk + fanout_chord_margin) / sfield.pitch,
            );
            for &(sx, sy) in &center {
                for (&oy, &ox) in disk_t.oy.iter().zip(disk_t.ox.iter()) {
                    let tx = sx + ox;
                    let ty = sy + oy;
                    if tx >= 0 && tx < nx as i32 && ty >= 0 && ty < ny as i32 {
                        per_net_neck[slot][trk.layer].push((tx, ty));
                    }
                }
            }
            let via_r = (0.5 * trk.width + 0.5 * r.default_via_diameter + clr_via_trk)
                .max(0.5 * trk.width + 0.5 * r.default_via_drill + r.clearance_hole_track)
                + via_chord_margin;
            let disk_v = DiskOffsets::for_radius_cells(via_r / sfield.pitch);
            for &(sx, sy) in &center {
                for (&oy, &ox) in disk_v.oy.iter().zip(disk_v.ox.iter()) {
                    let tx = sx + ox;
                    let ty = sy + oy;
                    if tx >= 0 && tx < nx as i32 && ty >= 0 && ty < ny as i32 {
                        per_net_via[slot].push((tx, ty));
                    }
                }
            }
        }

        // Deduplicate per net & build global reference-count base arrays.
        let mut base_neck = vec![0i16; total];
        let mut base_via = vec![0i16; plane];
        for slot in 0..=n_nets {
            for li in 0..nl {
                let cells = &mut per_net_neck[slot][li];
                cells.sort_unstable();
                cells.dedup();
                let base = li * plane;
                for &(gx, gy) in cells.iter() {
                    let idx = base + (gy as usize) * nx + (gx as usize);
                    base_neck[idx] = base_neck[idx].saturating_add(1);
                }
            }
            let vcells = &mut per_net_via[slot];
            vcells.sort_unstable();
            vcells.dedup();
            for &(gx, gy) in vcells.iter() {
                let xy = (gy as usize) * nx + (gx as usize);
                base_via[xy] = base_via[xy].saturating_add(1);
            }
        }

        // Drop the sentinel `n_nets` slot's cell lists (they remain permanently inside `base_*`).
        per_net_neck.pop();
        per_net_via.pop();

        // Precompute sparse per-net terminal open & own-via-open coordinates.
        let pad_by_id: HashMap<&str, &EnginePad> =
            board.pads.iter().map(|p| (p.id.as_str(), p)).collect();
        let mut net_term_open: Vec<Vec<(usize, i32, i32)>> = Vec::with_capacity(n_nets);
        let mut net_via_open: Vec<Vec<(i32, i32)>> = Vec::with_capacity(n_nets);
        for net in &board.nets {
            let mut to = Vec::new();
            let mut vo = Vec::new();
            for pid in &net.pad_ids {
                if let Some(pad) = pad_by_id.get(pid.as_str()) {
                    let (gx, gy) = sfield.xy_to_grid(pad.x, pad.y);
                    for &li in &pad.layers {
                        if li < nl {
                            to.push((li, gx, gy));
                        }
                    }
                    if let Some(cells) = sfield.pad_cells_by_pad.get(pid.as_str()) {
                        for &(li, cx, cy) in cells {
                            if li < nl {
                                to.push((li, cx, cy));
                            }
                        }
                    }
                    if pad.layers.len() > 1 {
                        vo.push((gx, gy));
                    }
                }
                if let Some(anc) = fanout.anchors.get(pid.as_str()) {
                    if anc.escaped {
                        let (agx, agy) = sfield.xy_to_grid(anc.x, anc.y);
                        for &li in &anc.layers {
                            if li < nl {
                                to.push((li, agx, agy));
                            }
                        }
                        if anc.layers.len() > 1 {
                            vo.push((agx, agy));
                        }
                    }
                }
            }
            to.sort_unstable();
            to.dedup();
            vo.sort_unstable();
            vo.dedup();
            net_term_open.push(to);
            net_via_open.push(vo);
        }

        self.buckets.insert(
            key,
            ResidentStaticBucket {
                base_neck,
                base_via,
                net_neck: per_net_neck,
                net_via: per_net_via,
                net_term_open,
                net_via_open,
            },
        );
    }

    /// Switch GPU resident `static_neck_dev`/`static_via_dev` to `net_idx` using
    /// O(net_pads) `fd_scatter` deltas (uploads full `base_*` only on bucket change).
    fn activate_net(
        &mut self,
        solver: &mut GpuWavefrontSolver,
        board: &EngineBoardInput,
        sfield: &StaticField,
        fanout: &Stage1Fanout,
        plane_plan: &PlaneAccessPlan,
        net_idx: usize,
        key: BucketKey,
    ) -> Result<(), EngineError> {
        self.ensure_bucket(board, sfield, fanout, plane_plan, key);
        let bucket = &self.buckets[&key];
        let nl = sfield.nl;

        if self.active_bucket != Some(key) {
            solver.upload_static_base(&bucket.base_neck, &bucket.base_via)?;
            self.active_bucket = Some(key);
            self.active_net = None;
        }
        if self.active_net != Some(net_idx) {
            if let Some(prev) = self.active_net {
                for li in 0..nl {
                    solver.scatter_static_neck_gpu(li, &bucket.net_neck[prev][li], 1)?;
                }
                solver.scatter_static_via_gpu(&bucket.net_via[prev], 1)?;
            }
            for li in 0..nl {
                solver.scatter_static_neck_gpu(li, &bucket.net_neck[net_idx][li], -1)?;
            }
            solver.scatter_static_via_gpu(&bucket.net_via[net_idx], -1)?;
            solver.upload_term_open_sparse(
                &bucket.net_term_open[net_idx],
                &bucket.net_via_open[net_idx],
            )?;
            self.active_net = Some(net_idx);
        }
        Ok(())
    }

    /// Reconstruct host arrays for the legacy `SimpleStep` diagnostic kernel mode only.
    fn build_simple_step_buffers(
        &self,
        key: BucketKey,
        net_idx: usize,
        sfield: &StaticField,
        demand_trk: &[i16],
        demand_via: &[i16],
        demand_drl: &[i16],
        history: &[f32],
        p_fac: f32,
        strict_hard: bool,
    ) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
        let bucket = &self.buckets[&key];
        let nl = sfield.nl;
        let ny = sfield.ny;
        let nx = sfield.nx;
        let plane = ny * nx;
        let total = nl * plane;

        let mut static_neck = bucket.base_neck.clone();
        for li in 0..nl {
            let base = li * plane;
            for &(gx, gy) in &bucket.net_neck[net_idx][li] {
                let idx = base + (gy as usize) * nx + (gx as usize);
                static_neck[idx] = (static_neck[idx] - 1).max(0);
            }
        }
        let mut static_via = bucket.base_via.clone();
        for &(gx, gy) in &bucket.net_via[net_idx] {
            let xy = (gy as usize) * nx + (gx as usize);
            static_via[xy] = (static_via[xy] - 1).max(0);
        }
        let mut term_open = vec![0u8; total];
        for &(l, gx, gy) in &bucket.net_term_open[net_idx] {
            term_open[l * plane + (gy as usize) * nx + (gx as usize)] = 1;
        }
        let mut own_via_open = vec![0u8; plane];
        for &(gx, gy) in &bucket.net_via_open[net_idx] {
            own_via_open[(gy as usize) * nx + (gx as usize)] = 1;
        }

        let mut pass = vec![1u8; total];
        let mut mult = vec![1.0f32; total];
        for i in 0..total {
            let is_term = term_open[i] != 0;
            if !is_term
                && (sfield.hard_perm[i] != 0
                    || static_neck[i] > 0
                    || (strict_hard && demand_trk[i] > 0))
            {
                pass[i] = 0;
            }
            let dt = demand_trk[i].max(0) as f32;
            let dv = demand_via[i % plane].max(0) as f32;
            mult[i] = history[i] * (1.0 + p_fac * (dt + 0.5 * dv));
        }
        let mut vok = vec![0u8; plane];
        for xy in 0..plane {
            let ok = own_via_open[xy] != 0
                || (sfield.hard_hole[xy] == 0
                    && static_via[xy] <= 0
                    && demand_drl[xy] <= 0
                    && (!strict_hard || demand_via[xy] <= 0));
            vok[xy] = u8::from(ok);
        }
        (pass, vok, mult)
    }
}

fn scatter_task_demand_gpu(
    solver: &mut GpuWavefrontSolver,
    rt: &RoutedTask,
    sign: i32,
    include_drill: bool,
    nl: usize,
) -> Result<(), EngineError> {
    for li in 0..nl {
        let lc: Vec<(i32, i32)> = rt
            .track_halo_cells
            .iter()
            .filter(|c| c.0 == li)
            .map(|c| (c.1, c.2))
            .collect();
        if !lc.is_empty() {
            solver.scatter_demand_track_gpu(li, &lc, sign)?;
        }
        if !rt.via_trk_halo.is_empty() {
            solver.scatter_demand_track_gpu(li, &rt.via_trk_halo, sign)?;
        }
    }
    if !rt.via_via_halo.is_empty() {
        solver.scatter_demand_via_gpu(&rt.via_via_halo, sign)?;
    }
    if !rt.trk_via_halo.is_empty() {
        solver.scatter_demand_via_gpu(&rt.trk_via_halo, sign)?;
    }
    if include_drill && !rt.via_drl_halo.is_empty() {
        solver.scatter_demand_drl_gpu(&rt.via_drl_halo, sign)?;
    }
    Ok(())
}

fn stamp_or_unstamp_host(
    routed: &RoutedTask,
    sign: i16,
    include_drill: bool,
    nl: usize,
    ny: usize,
    nx: usize,
    demand_trk: &mut [i16],
    demand_via: &mut [i16],
    demand_drl: &mut [i16],
) {
    let plane = ny * nx;
    for &(l, gx, gy) in &routed.track_halo_cells {
        if l < nl && gx >= 0 && gx < nx as i32 && gy >= 0 && gy < ny as i32 {
            let idx = l * plane + (gy as usize) * nx + (gx as usize);
            demand_trk[idx] = (demand_trk[idx] + sign).max(0);
        }
    }
    for &(gx, gy) in &routed.via_trk_halo {
        if gx >= 0 && gx < nx as i32 && gy >= 0 && gy < ny as i32 {
            let xy = (gy as usize) * nx + (gx as usize);
            for l in 0..nl {
                demand_trk[l * plane + xy] = (demand_trk[l * plane + xy] + sign).max(0);
            }
        }
    }
    for &(gx, gy) in &routed.via_via_halo {
        if gx >= 0 && gx < nx as i32 && gy >= 0 && gy < ny as i32 {
            let xy = (gy as usize) * nx + (gx as usize);
            demand_via[xy] = (demand_via[xy] + sign).max(0);
        }
    }
    for &(gx, gy) in &routed.trk_via_halo {
        if gx >= 0 && gx < nx as i32 && gy >= 0 && gy < ny as i32 {
            let xy = (gy as usize) * nx + (gx as usize);
            demand_via[xy] = (demand_via[xy] + sign).max(0);
        }
    }
    if include_drill {
        for &(gx, gy) in &routed.via_drl_halo {
            if gx >= 0 && gx < nx as i32 && gy >= 0 && gy < ny as i32 {
                let xy = (gy as usize) * nx + (gx as usize);
                demand_drl[xy] = (demand_drl[xy] + sign).max(0);
            }
        }
    }
}

fn dilate_cells_fast(
    src_cells: &[(i32, i32)],
    offsets: &DiskOffsets,
    ny: usize,
    nx: usize,
    solver: &mut GpuWavefrontSolver,
) -> Result<Vec<(i32, i32)>, EngineError> {
    if src_cells.is_empty() || offsets.is_empty() {
        return Ok(Vec::new());
    }
    // Use GPU fd_disk_or_bits for large stamps; use sparse CPU dilation for small edges
    // to avoid multi-megabyte full-plane DtoH readbacks on every MST task.
    if src_cells.len() * offsets.len() >= 16_384 {
        return solver.dilate_disk_gpu(src_cells, offsets);
    }
    let mut out = Vec::with_capacity(src_cells.len() * offsets.len());
    let nxi = nx as i32;
    let nyi = ny as i32;
    for &(sx, sy) in src_cells {
        for (&oy, &ox) in offsets.oy.iter().zip(offsets.ox.iter()) {
            let tx = sx + ox;
            let ty = sy + oy;
            if tx >= 0 && tx < nxi && ty >= 0 && ty < nyi {
                out.push((tx, ty));
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

fn build_routed_task_halos(
    tracks: Vec<EngineTrack>,
    vias: Vec<EngineVia>,
    center_cells: Vec<(usize, i32, i32)>,
    width: f64,
    clr_trk: f64,
    clr_via_trk: f64,
    clr_hole_trk: f64,
    via_dia: f64,
    via_drill: f64,
    clr_via_via: f64,
    clr_hole_hole: f64,
    sfield: &StaticField,
    solver: &mut GpuWavefrontSolver,
) -> Result<RoutedTask, EngineError> {
    let chord_margin = 0.25 * sfield.pitch;
    let via_chord_margin = if sfield.pitch <= 3.0 {
        0.55 * sfield.pitch
    } else {
        0.85 * sfield.pitch
    };
    let disk_trk = DiskOffsets::for_radius_cells((width + clr_trk + chord_margin) / sfield.pitch);
    let via_trk_dist = (0.5 * via_dia + 0.5 * width + clr_via_trk)
        .max(0.5 * via_drill + 0.5 * width + clr_hole_trk);
    let disk_via_trk = DiskOffsets::for_radius_cells((via_trk_dist + via_chord_margin) / sfield.pitch);
    let via_via_dist = (via_dia + clr_via_via).max(via_drill + clr_hole_hole);
    let disk_via_via =
        DiskOffsets::for_radius_cells((via_via_dist + via_chord_margin) / sfield.pitch);
    let disk_drl =
        DiskOffsets::for_radius_cells((via_drill + clr_hole_hole + via_chord_margin) / sfield.pitch);

    // Group centerline cells per layer and dilate (sparse CPU for small edges, GPU fd_disk_or_bits for large).
    let mut track_halo_cells = Vec::new();
    let mut all_track_src_2d: Vec<(i32, i32)> = Vec::new();
    for li in 0..sfield.nl {
        let mut layer_src: Vec<(i32, i32)> = Vec::new();
        for t in &tracks {
            if t.layer == li {
                layer_src.extend(sfield.rasterize_track_cells(&t.points));
            }
        }
        layer_src.sort_unstable();
        layer_src.dedup();
        if !layer_src.is_empty() {
            all_track_src_2d.extend(layer_src.iter().copied());
            let grown = dilate_cells_fast(&layer_src, &disk_trk, sfield.ny, sfield.nx, solver)?;
            for (gx, gy) in grown {
                track_halo_cells.push((li, gx, gy));
            }
        }
    }
    all_track_src_2d.sort_unstable();
    all_track_src_2d.dedup();
    let trk_via_halo = if all_track_src_2d.is_empty() {
        Vec::new()
    } else {
        dilate_cells_fast(&all_track_src_2d, &disk_via_trk, sfield.ny, sfield.nx, solver)?
    };

    let mut via_src: Vec<(i32, i32)> = vias
        .iter()
        .map(|v| sfield.xy_to_grid(v.x, v.y))
        .collect();
    via_src.sort_unstable();
    via_src.dedup();

    let via_trk_halo = if via_src.is_empty() {
        Vec::new()
    } else {
        dilate_cells_fast(&via_src, &disk_via_trk, sfield.ny, sfield.nx, solver)?
    };
    let via_via_halo = if via_src.is_empty() {
        Vec::new()
    } else {
        dilate_cells_fast(&via_src, &disk_via_via, sfield.ny, sfield.nx, solver)?
    };
    let via_drl_halo = if via_src.is_empty() {
        Vec::new()
    } else {
        dilate_cells_fast(&via_src, &disk_drl, sfield.ny, sfield.nx, solver)?
    };

    Ok(RoutedTask {
        tracks,
        vias,
        center_cells,
        track_halo_cells,
        via_trk_halo,
        via_via_halo,
        trk_via_halo,
        via_drl_halo,
    })
}

/// Detect conflicting task indices using exact 1x-radius (halo vs center) symmetry:
/// - Track-to-Track: `track_halo_cells` (1x) vs foreign `center_cells` (0x)
/// - Via-to-Track:   `via_trk_halo` (1x) vs foreign `center_cells` (0x)
/// - Via-to-Via:     `via_via_halo` (1x) vs foreign `via_centers` (0x)
/// - Hole-to-Hole:   `via_drl_halo` (1x) vs any other task's `via_centers` (0x, incl. same net)
fn detect_conflicts(
    tasks: &[ConnTask],
    routed: &[Option<RoutedTask>],
    sfield: &StaticField,
) -> (HashSet<usize>, Vec<(usize, i32, i32)>) {
    let nl = sfield.nl;
    let ny = sfield.ny;
    let nx = sfield.nx;
    let plane = ny * nx;
    let total = nl * plane;
    let mut center_trk = vec![usize::MAX; total];
    let mut center_via = vec![usize::MAX; plane];
    let mut bad_tasks = HashSet::new();
    let mut bump_cells = Vec::new();

    // Pass 1: Stamp exact 0x centerlines & via centers; flag exact-cell collisions immediately.
    let mut via_centers: Vec<Vec<(i32, i32)>> = vec![Vec::new(); routed.len()];
    for (ti, slot) in routed.iter().enumerate() {
        let Some(rt) = slot.as_ref() else {
            continue;
        };
        let net_id = tasks[ti].net_idx;
        for &(l, gx, gy) in &rt.center_cells {
            if l < nl && gx >= 0 && gx < nx as i32 && gy >= 0 && gy < ny as i32 {
                let idx = l * plane + (gy as usize) * nx + (gx as usize);
                let prev = center_trk[idx];
                if prev != usize::MAX && tasks[prev].net_idx != net_id {
                    bad_tasks.insert(prev);
                    bad_tasks.insert(ti);
                    bump_cells.push((l, gx, gy));
                } else {
                    center_trk[idx] = ti;
                }
            }
        }
        let mut vcs: Vec<(i32, i32)> = rt
            .vias
            .iter()
            .map(|v| sfield.xy_to_grid(v.x, v.y))
            .collect();
        vcs.sort_unstable();
        vcs.dedup();
        for &(gx, gy) in &vcs {
            if gx >= 0 && gx < nx as i32 && gy >= 0 && gy < ny as i32 {
                let xy = (gy as usize) * nx + (gx as usize);
                let prev = center_via[xy];
                if prev != usize::MAX && prev != ti {
                    bad_tasks.insert(prev);
                    bad_tasks.insert(ti);
                    for l in 0..nl {
                        bump_cells.push((l, gx, gy));
                    }
                } else {
                    center_via[xy] = ti;
                }
            }
        }
        via_centers[ti] = vcs;
    }

    // Pass 2: Check each task's 1x clearance halos against other tasks' 0x centers.
    for (ti, slot) in routed.iter().enumerate() {
        let Some(rt) = slot.as_ref() else {
            continue;
        };
        let net_id = tasks[ti].net_idx;
        for &(l, gx, gy) in &rt.track_halo_cells {
            if l < nl && gx >= 0 && gx < nx as i32 && gy >= 0 && gy < ny as i32 {
                let idx = l * plane + (gy as usize) * nx + (gx as usize);
                let other = center_trk[idx];
                if other != usize::MAX && tasks[other].net_idx != net_id {
                    bad_tasks.insert(other);
                    bad_tasks.insert(ti);
                    bump_cells.push((l, gx, gy));
                }
            }
        }
        for &(gx, gy) in &rt.via_trk_halo {
            if gx >= 0 && gx < nx as i32 && gy >= 0 && gy < ny as i32 {
                let xy = (gy as usize) * nx + (gx as usize);
                for l in 0..nl {
                    let other = center_trk[l * plane + xy];
                    if other != usize::MAX && tasks[other].net_idx != net_id {
                        bad_tasks.insert(other);
                        bad_tasks.insert(ti);
                        bump_cells.push((l, gx, gy));
                    }
                }
            }
        }
        for &(gx, gy) in &rt.via_via_halo {
            if gx >= 0 && gx < nx as i32 && gy >= 0 && gy < ny as i32 {
                let xy = (gy as usize) * nx + (gx as usize);
                let other = center_via[xy];
                if other != usize::MAX && tasks[other].net_idx != net_id {
                    bad_tasks.insert(other);
                    bad_tasks.insert(ti);
                    for l in 0..nl {
                        bump_cells.push((l, gx, gy));
                    }
                }
            }
        }
        for &(gx, gy) in &rt.via_drl_halo {
            if gx >= 0 && gx < nx as i32 && gy >= 0 && gy < ny as i32 {
                let xy = (gy as usize) * nx + (gx as usize);
                let other = center_via[xy];
                // Hole-to-Hole applies even on the SAME net!
                if other != usize::MAX && other != ti {
                    bad_tasks.insert(other);
                    bad_tasks.insert(ti);
                    for l in 0..nl {
                        bump_cells.push((l, gx, gy));
                    }
                }
            }
        }
    }
    let _ = via_centers;
    (bad_tasks, bump_cells)
}

/// Top-level PathFinder GPU routing pipeline.
pub fn route_board(
    board: &EngineBoardInput,
    cfg: &EngineRouteConfig,
) -> Result<EngineRouteResult, EngineError> {
    route_board_with_skip(board, cfg, None)
}

/// PathFinder GPU routing pipeline with optional pre-connected manual pad pairs to skip.
pub fn route_board_with_skip(
    board: &EngineBoardInput,
    cfg: &EngineRouteConfig,
    skip_pairs: Option<&std::collections::BTreeSet<(String, String, String)>>,
) -> Result<EngineRouteResult, EngineError> {
    let t0 = Instant::now();
    let trace = std::env::var_os("GPUROUTER_TRACE").is_some();
    let pitch = if cfg.pitch_mil > 0.0 {
        cfg.pitch_mil
    } else {
        board.rules.pitch_mil
    };
    let sfield = StaticField::build(board, pitch);
    let mut solver = GpuWavefrontSolver::new(&sfield, cfg)?;
    if trace {
        eprintln!(
            "[TRACE] StaticField+GPU init: {:.1} ms (grid {}x{}x{} = {}M)",
            t0.elapsed().as_secs_f64() * 1000.0,
            sfield.nl,
            sfield.nx,
            sfield.ny,
            (sfield.nl * sfield.nx * sfield.ny) as f64 / 1e6
        );
    }

    let nl = sfield.nl;
    let ny = sfield.ny;
    let nx = sfield.nx;
    let plane = ny * nx;
    let total = nl * plane;

    // Sort nets deterministically: priority desc, then net name asc.
    let mut net_order: Vec<usize> = (0..board.nets.len()).collect();
    net_order.sort_by(|&a, &b| {
        board.nets[b]
            .priority
            .cmp(&board.nets[a].priority)
            .then_with(|| board.nets[a].name.cmp(&board.nets[b].name))
    });

    let pad_by_id: HashMap<&str, &EnginePad> =
        board.pads.iter().map(|p| (p.id.as_str(), p)).collect();

    // 1. Automatic plane/pour pad access on multilayer pour boards (M3 6L, M4 8L HDI).
    let plane_plan = if cfg.force_plane_access || should_activate_plane_access(board) {
        plan_plane_access(board, &[], &[], 50.0, 5.0, true)
    } else {
        PlaneAccessPlan::default()
    };
    let pour_net_set: HashSet<&str> = board.pour_nets.iter().map(String::as_str).collect();

    let selected_set: HashSet<&str> = cfg.selected_nets.iter().map(String::as_str).collect();
    let guided_set: HashSet<&str> = cfg.guided_nets.iter().map(String::as_str).collect();
    let corridor_by_net: HashMap<&str, usize> = cfg
        .guided_net_corridor
        .iter()
        .map(|(n, ci)| (n.as_str(), *ci))
        .collect();
    let guide_pass_deltas = cfg.guide_pass_deltas.clone();
    if let Some(ref gf) = cfg.gpu_guide_field {
        solver.upload_guide_field(&gf.sdf, &gf.s_param, &gf.tan_dir)?;
    }

    // Build deterministic MST connection tasks + resident GPU static obstacle manager.
    let mut static_mgr = ResidentStaticManager::new(board, &sfield);
    let mut tasks: Vec<ConnTask> = Vec::new();
    let mut total_board_tasks = 0usize;
    let mut plane_exempt_tasks = 0usize;

    // Guide mode: restrict routing to target nets (guided / selected), and give
    // guided nets Priority 0 occupancy (assembled as a contiguous prefix) while
    // unguided nets keep the original ordering. When no guide is supplied this
    // branch is never entered and `net_order` is untouched.
    let mut task_net_filter: Option<HashSet<usize>> = None;
    let guide_active = cfg.guide_pass_deltas.is_some()
        || !cfg.selected_nets.is_empty()
        || cfg.guided_only;
    if guide_active {
        let mut allowed = Vec::new();
        for &ni in &net_order {
            let name = board.nets[ni].name.as_str();
            // `selected_nets` restricts routing to those nets in either scope;
            // `guided_only` additionally restricts to guide-matched nets.
            let is_target = if !selected_set.is_empty() {
                selected_set.contains(name)
            } else if cfg.guided_only {
                guided_set.contains(name)
            } else {
                true
            };
            if is_target {
                allowed.push(ni);
            }
        }
        task_net_filter = Some(allowed.into_iter().collect());
        let order_rank: HashMap<usize, usize> = net_order
            .iter()
            .enumerate()
            .map(|(pos, &ni)| (ni, pos))
            .collect();
        let guided_first = |ni: &usize| -> (u8, usize) {
            let name = board.nets[*ni].name.as_str();
            let g = if guided_set.contains(name) { 0u8 } else { 1u8 };
            (g, order_rank.get(ni).copied().unwrap_or(usize::MAX))
        };
        net_order.sort_by_key(guided_first);
    }

    for &ni in &net_order {
        let net = &board.nets[ni];
        if let Some(ref allowed) = task_net_filter {
            if !allowed.contains(&ni) {
                continue;
            }
        }
        let mut net_pads: Vec<&EnginePad> = net
            .pad_ids
            .iter()
            .filter_map(|id| pad_by_id.get(id.as_str()).copied())
            .collect();
        net_pads.sort_by(|a, b| a.id.cmp(&b.id));
        if net_pads.len() < 2 {
            continue;
        }
        let width = if net.width_mil > 0.0 {
            net.width_mil
        } else {
            board.rules.default_track_width
        };
        let clr = if net.clearance_mil > 0.0 {
            net.clearance_mil
        } else {
            board.rules.clearance_track_track
        };
        let edges = mst_edges(&net_pads);
        let mut non_skipped_edges: Vec<(usize, usize)> = Vec::with_capacity(edges.len());
        for (u, v) in edges {
            let (pa, pb) = if net_pads[u].id <= net_pads[v].id {
                (net_pads[u].id.clone(), net_pads[v].id.clone())
            } else {
                (net_pads[v].id.clone(), net_pads[u].id.clone())
            };
            if let Some(skips) = skip_pairs {
                if skips.contains(&(net.name.clone(), pa, pb)) {
                    continue;
                }
            }
            non_skipped_edges.push((u, v));
        }
        total_board_tasks += non_skipped_edges.len();

        // Exempt pads already verified on an internal copper pour from long-trace MST routing.
        if plane_plan.summary.active && pour_net_set.contains(net.name.as_str()) {
            let mut attached: Vec<&EnginePad> = Vec::new();
            let mut unattached: Vec<&EnginePad> = Vec::new();
            for &p in &net_pads {
                if plane_plan.plane_pad_ids.contains(&p.id) {
                    attached.push(p);
                } else {
                    unattached.push(p);
                }
            }
            if !attached.is_empty() {
                let mut added_for_net = 0usize;
                for up in &unattached {
                    // Connect each unattached pour-net pad to its nearest plane-attached pad.
                    let mut best: Option<(i64, &str, &EnginePad)> = None;
                    for &ap in &attached {
                        let d = (up.x - ap.x).hypot(up.y - ap.y);
                        let key = ((d * 10000.0).round() as i64, ap.id.as_str());
                        if best.map(|(bd, bid, _)| key < (bd, bid)).unwrap_or(true) {
                            best = Some((key.0, key.1, ap));
                        }
                    }
                    if let Some((_, _, ap)) = best {
                        tasks.push(ConnTask {
                            net_idx: ni,
                            net_name: net.name.clone(),
                            width,
                            clearance: clr,
                            src_pad_id: up.id.clone(),
                            dst_pad_id: ap.id.clone(),
                        });
                        added_for_net += 1;
                    }
                }
                plane_exempt_tasks += non_skipped_edges.len().saturating_sub(added_for_net);
                continue;
            }
        }

        for (u, v) in non_skipped_edges {
            tasks.push(ConnTask {
                net_idx: ni,
                net_name: net.name.clone(),
                width,
                clearance: clr,
                src_pad_id: net_pads[u].id.clone(),
                dst_pad_id: net_pads[v].id.clone(),
            });
        }
    }

    let mut active_pad_ids: HashSet<String> = HashSet::new();
    for t in &tasks {
        active_pad_ids.insert(t.src_pad_id.clone());
        active_pad_ids.insert(t.dst_pad_id.clone());
    }
    let fanout = if cfg.max_pf_iters >= 8 {
        generate_stage1_fanout_with_existing(
            board,
            [sfield.origin_x, sfield.origin_y],
            pitch,
            &active_pad_ids,
            &plane_plan.tracks,
            &plane_plan.vias,
        )
    } else {
        Stage1Fanout::default()
    };
    if trace {
        eprintln!(
            "[TRACE] plane+fanout done at {:.1} ms: tasks={} (exempt={}/{}) plane_vias={} bga_uvias={} stubs={}",
            t0.elapsed().as_secs_f64() * 1000.0,
            tasks.len(),
            plane_exempt_tasks,
            total_board_tasks,
            plane_plan.vias.len(),
            fanout.bga_microvia_count,
            fanout.escape_stub_count
        );
    }

    // Apply fine-pitch neckdown width to any MST task touching a tight QFN/FPC/BGA escaped stub.
    let mut net_effective_width: HashMap<usize, f64> = HashMap::new();
    for task in &mut tasks {
        let mut w = task.width;
        if let Some(nw) = fanout.anchors.get(&task.src_pad_id).and_then(|a| a.neck_width_mil) {
            w = w.min(nw);
        }
        if let Some(nw) = fanout.anchors.get(&task.dst_pad_id).and_then(|a| a.neck_width_mil) {
            w = w.min(nw);
        }
        task.width = w;
        net_effective_width
            .entry(task.net_idx)
            .and_modify(|ew| *ew = ew.min(w))
            .or_insert(w);
    }

    // Prioritize compact fine-pitch escaped nets (<= 4 pins with Stage-1 escape stubs) ahead of
    // large (>= 8 pin) board-wide power webs so power trunks never barricade QFN/BGA escape lanes.
    if fanout.escape_stub_count > 0 || fanout.bga_microvia_count > 0 {
        let prioritize_diff_first = plane_plan.summary.active;
        tasks.sort_by(|a, b| {
            let rank = |t: &ConnTask| -> (u8, i32) {
                let net = &board.nets[t.net_idx];
                let pins = net.pad_ids.len();
                let has_neck = fanout
                    .anchors
                    .get(&t.src_pad_id)
                    .and_then(|x| x.neck_width_mil)
                    .is_some()
                    || fanout
                        .anchors
                        .get(&t.dst_pad_id)
                        .and_then(|x| x.neck_width_mil)
                        .is_some();
                let bucket = if prioritize_diff_first {
                    if net.is_diff_pair {
                        0u8
                    } else if has_neck && pins <= 4 {
                        1u8
                    } else if pins <= 6 {
                        2u8
                    } else {
                        3u8
                    }
                } else if has_neck && pins <= 4 {
                    0u8
                } else if net.is_diff_pair {
                    1u8
                } else if pins <= 6 {
                    2u8
                } else {
                    3u8
                };
                (bucket, -net.priority)
            };
            rank(a)
                .cmp(&rank(b))
                .then_with(|| a.net_name.cmp(&b.net_name))
        });
    }

    let anchor_of = |pad_id: &str| -> ([f64; 2], Vec<usize>) {
        if let Some(anc) = fanout.anchors.get(pad_id) {
            ([anc.x, anc.y], anc.layers.clone())
        } else {
            let p = pad_by_id[pad_id];
            ([p.x, p.y], p.layers.clone())
        }
    };

    let mut demand_trk = vec![0i16; total];
    let mut demand_via = vec![0i16; plane];
    let mut demand_drl = vec![0i16; plane];
    // Stamp Stage-1 fanout + plane_access via drill barrels into demand_drl using each via's
    // actual drill size so Hole-to-Hole clearance (including same-net!) is respected.
    for v in plane_plan.vias.iter().chain(fanout.vias.iter()) {
        let r_drl = 0.5 * v.drill
            + 0.5 * board.rules.default_via_drill
            + board.rules.clearance_hole_hole
            + 0.5 * sfield.pitch;
        let drl_disk = DiskOffsets::for_radius_cells(r_drl / sfield.pitch);
        let (vx, vy) = sfield.xy_to_grid(v.x, v.y);
        for (&oy, &ox) in drl_disk.oy.iter().zip(drl_disk.ox.iter()) {
            let gx = vx + ox;
            let gy = vy + oy;
            if gx >= 0 && gx < nx as i32 && gy >= 0 && gy < ny as i32 {
                let xy = (gy as usize) * nx + (gx as usize);
                demand_drl[xy] = demand_drl[xy].saturating_add(1);
            }
        }
    }
    let mut history = vec![1.0f32; total];
    let mut routed: Vec<Option<RoutedTask>> = (0..tasks.len()).map(|_| None).collect();
    let mut demand_dirty = true;

    let mut p_fac = cfg.p_fac_init;
    let mut pf_iters_run = 0usize;
    let mut conflicts_remaining = 0usize;
    let mut best_score = usize::MAX;
    let mut stale_rounds = 0usize;

    // Two-phase negotiated-congestion schedule:
    // - Phase 1 (short negotiated warmup): strict_hard = false while p_fac & history escalate
    //   rapidly so conflicting nets spread apart without catastrophic early drop-out.
    // - Phase 2 (strict endgame): strict_hard = true for the remaining iterations (or earlier
    //   once conflicts drop low), tracking the best strict snapshot so we never regress.
    let negotiate_end = if cfg.max_pf_iters <= 4 {
        1
    } else if total >= 5_000_000 {
        3
    } else {
        4
    };
    let mut in_strict_phase = false;
    let mut best_strict_key: (usize, usize) = (usize::MAX, usize::MAX);
    let mut best_strict_routed: Option<Vec<Option<RoutedTask>>> = None;

    for pf_it in 0..cfg.max_pf_iters {
        pf_iters_run = pf_it + 1;
        let strict_hard = in_strict_phase || pf_it >= negotiate_end;
        if strict_hard && !in_strict_phase {
            in_strict_phase = true;
            best_score = usize::MAX;
            stale_rounds = 0;
        }

        // Sync demand + history once at the start of each iteration if ripped/bumped.
        if demand_dirty {
            solver.sync_demand_and_history(&demand_trk, &demand_via, &demand_drl, &history)?;
            demand_dirty = false;
        }

        // On 6L+ multi-pour HDI boards (M3/M4), group unrouted tasks into deterministic
        // disjoint-ROI / distinct-net batches via `batch_plan.rs`; on 2L/4L boards preserve
        // net-grouped task priority ordering for optimal QFN/fine-pitch net completion.
        let use_batch_plan = plane_plan.summary.active;
        let bplan = if use_batch_plan {
            let mut batch_specs: Vec<BatchTaskSpec> = Vec::new();
            for ti in 0..tasks.len() {
                if routed[ti].is_some() {
                    continue;
                }
                let (sxy, _) = anchor_of(&tasks[ti].src_pad_id);
                let (dxy, _) = anchor_of(&tasks[ti].dst_pad_id);
                batch_specs.push(BatchTaskSpec {
                    task_idx: ti,
                    net_idx: tasks[ti].net_idx,
                    src_xy: sxy,
                    dst_xy: dxy,
                });
            }
            plan_batches(&batch_specs, 16, 20.0)
        } else {
            let single: Vec<usize> = (0..tasks.len()).filter(|&i| routed[i].is_none()).collect();
            crate::batch_plan::BatchPlan {
                batches: if single.is_empty() {
                    Vec::new()
                } else {
                    vec![single]
                },
                rois: Vec::new(),
                max_batch: 1,
            }
        };

        // Route all unrouted tasks in deterministic disjoint-ROI batch order.
        for batch in &bplan.batches {
            for &ti in batch {
                if routed[ti].is_some() {
                    continue;
                }
                // Per-net scalar guide parameters for the directional V24 GPU kernel.
                if let Some(ref gf) = cfg.gpu_guide_field {
                    let net_name = tasks[ti].net_name.as_str();
                    let ci = corridor_by_net.get(net_name).copied();
                    let (mask, d_star, target_s, release_r, alpha) = match ci {
                        Some(c) => {
                            let mut m = 0i32;
                            if gf.preferred_layers.get(c).map(|v| v.is_empty()).unwrap_or(true) {
                                m = (1i32 << nl) - 1;
                            } else {
                                for &l in gf.preferred_layers.get(c).unwrap() {
                                    if l < 32 { m |= 1i32 << l; }
                                }
                            }
                            let d = gf.lane_offsets.get(net_name).copied().unwrap_or(0.0) as f32;
                            let ts = gf.target_s_by_net.get(net_name).copied().unwrap_or(1.0);
                            (m, d, ts, gf.release_r, gf.alpha * gf.corridor_strength.get(c).copied().unwrap_or(1.0))
                        }
                        None => ((1i32 << nl) - 1, 0.0, 1.0, gf.release_r, gf.alpha * 0.35),
                    };
                    solver.set_guide_params(d_star, target_s, release_r, alpha, gf.beta, mask);
                }
                // Guide soft-potential injection: compose the existing `history`
                // cell-cost multiplier with the non-negative, capped guide delta
                // and upload only `history_dev` (zero PTX recompilation).
                if let Some(ref deltas) = guide_pass_deltas {
                    let pass_idx = if pf_it == 0 { 0 } else { 1 }.min(deltas.len() - 1);
                    let delta = &deltas[pass_idx];
                    let guide_ci = corridor_by_net.get(tasks[ti].net_name.as_str()).copied();
                    let layers: &[usize] = match guide_ci {
                        Some(ci) => cfg.guide_preferred_layers.get(ci).map(|v| v.as_slice()).unwrap_or(&[]),
                        None => &[],
                    };
                    if let Some(composed) = compose_guide_history(&history, nl, delta, layers) {
                        solver.sync_history_only(&composed)?;
                    }
                }

                let task = &tasks[ti];
                let eff_w = net_effective_width
                    .get(&task.net_idx)
                    .copied()
                    .unwrap_or(task.width);
                let bkey = ResidentStaticManager::bucket_key_for(board, eff_w, task.clearance);

                // Activate net on GPU via resident static base + incremental fd_scatter deltas.
                static_mgr.activate_net(
                    &mut solver,
                    board,
                    &sfield,
                    &fanout,
                    &plane_plan,
                    task.net_idx,
                    bkey,
                )?;

                // Temporarily unstamp same-net sibling track/via halos on host AND GPU via fd_scatter
                // (KEEP drill holes stamped so Hole-to-Hole clearance is enforced even on same net!).
                let mut same_net_indices = Vec::new();
                for (oi, slot) in routed.iter().enumerate() {
                    if tasks[oi].net_idx == task.net_idx {
                        if let Some(rt) = slot.as_ref() {
                            stamp_or_unstamp_host(
                                rt,
                                -1,
                                false,
                                nl,
                                ny,
                                nx,
                                &mut demand_trk,
                                &mut demand_via,
                                &mut demand_drl,
                            );
                            scatter_task_demand_gpu(&mut solver, rt, -1, false, nl)?;
                            same_net_indices.push(oi);
                        }
                    }
                }

                // Seed exact Stage-1 fanout anchor (escaped stub tip / via-in-pad, or pad center).
                let (src_xy, src_layers) = anchor_of(&task.src_pad_id);
                let (dst_xy, dst_layers) = anchor_of(&task.dst_pad_id);
                let (sgx, sgy) = sfield.xy_to_grid(src_xy[0], src_xy[1]);
                let (dgx, dgy) = sfield.xy_to_grid(dst_xy[0], dst_xy[1]);

                let sources: Vec<(usize, i32, i32)> = src_layers
                    .iter()
                    .copied()
                    .filter(|&l| l < nl)
                    .map(|l| (l, sgx, sgy))
                    .collect();
                let src_is_multi_copper = false;
                let targets: Vec<(usize, i32, i32)> = dst_layers
                    .iter()
                    .copied()
                    .filter(|&l| l < nl)
                    .map(|l| (l, dgx, dgy))
                    .collect();

                // Build simple-step buffers only if SimpleStep mode is requested.
                let (pass_s, via_s, mult_s) = if cfg.kernel_mode == WavefrontKernelMode::SimpleStep {
                    let (p, v, m) = static_mgr.build_simple_step_buffers(
                        bkey,
                        task.net_idx,
                        &sfield,
                        &demand_trk,
                        &demand_via,
                        &demand_drl,
                        &history,
                        p_fac,
                        strict_hard,
                    );
                    (Some(p), Some(v), Some(m))
                } else {
                    (None, None, None)
                };

                // Progressive ROI-windowed GPU wavefront (24 -> 64 -> 140 -> 280 -> full board).
                // On 6L+ multi-pour HDI grids (9M-13M cells), skip repeated full-board scans on
                // intermediate strict iterations (280 cells already spans ~1,400 mil).
                let full_board_allowed = !plane_plan.summary.active
                    || !strict_hard
                    || pf_it == negotiate_end
                    || pf_it + 1 == cfg.max_pf_iters;
                let roi_margins: &[i32] = if full_board_allowed {
                    &[24, 64, 140, 280, i32::MAX / 4]
                } else {
                    &[24, 64, 140, 280]
                };
                let mut maybe_path: Option<LatticePath> = None;
                for &m_cells in roi_margins {
                    let roi = if m_cells >= i32::MAX / 8 {
                        (0, 0, (nx as i32) - 1, (ny as i32) - 1)
                    } else {
                        (
                            (sgx.min(dgx) - m_cells).max(0),
                            (sgy.min(dgy) - m_cells).max(0),
                            (sgx.max(dgx) + m_cells).min((nx as i32) - 1),
                            (sgy.max(dgy) + m_cells).min((ny as i32) - 1),
                        )
                    };
                    let roi_w = (roi.2 - roi.0 + 1) as usize;
                    let roi_h = (roi.3 - roi.1 + 1) as usize;
                    let roi_iters = cfg.max_wf_iters.min((roi_w + roi_h) * 2 + 64).max(64);
                    maybe_path = solver.solve_connection_roi(
                        cfg.kernel_mode,
                        &sources,
                        &targets,
                        roi,
                        cfg.via_cost,
                        p_fac,
                        strict_hard,
                        roi_iters,
                        pass_s.as_deref(),
                        via_s.as_deref(),
                        mult_s.as_deref(),
                    )?;
                    if maybe_path.is_some() {
                        break;
                    }
                    if roi.0 == 0 && roi.1 == 0 && roi.2 == (nx as i32) - 1 && roi.3 == (ny as i32) - 1 {
                        break;
                    }
                }

                // Restore same-net sibling copper BEFORE stamping this task (drills stayed stamped).
                for &oi in &same_net_indices {
                    if let Some(rt) = routed[oi].as_ref() {
                        stamp_or_unstamp_host(
                            rt,
                            1,
                            false,
                            nl,
                            ny,
                            nx,
                            &mut demand_trk,
                            &mut demand_via,
                            &mut demand_drl,
                        );
                        scatter_task_demand_gpu(&mut solver, rt, 1, false, nl)?;
                    }
                }

                if let Some(path) = maybe_path {
                    let start_exact = if src_is_multi_copper
                        && path.steps[0].1 != sgx
                        || src_is_multi_copper && path.steps[0].2 != sgy
                    {
                        None
                    } else {
                        Some(src_xy)
                    };
                    let (tracks, vias) = lattice_path_to_primitives(
                        &task.net_name,
                        &path,
                        start_exact,
                        dst_xy,
                        &sfield,
                        task.width,
                        board.rules.default_via_diameter,
                        board.rules.default_via_drill,
                    );
                    let mut center_cells = path.steps.clone();
                    center_cells.sort_unstable();
                    center_cells.dedup();
                    let rt = build_routed_task_halos(
                        tracks,
                        vias,
                        center_cells,
                        task.width,
                        task.clearance.max(board.rules.clearance_track_track),
                        task.clearance.max(board.rules.clearance_via_track),
                        board.rules.clearance_hole_track,
                        board.rules.default_via_diameter,
                        board.rules.default_via_drill,
                        board.rules.clearance_via_via,
                        board.rules.clearance_hole_hole,
                        &sfield,
                        &mut solver,
                    )?;
                    // Mirror track/via/drill demand stamps directly on GPU via fd_scatter*.
                    scatter_task_demand_gpu(&mut solver, &rt, 1, true, nl)?;
                    stamp_or_unstamp_host(
                        &rt,
                        1,
                        true,
                        nl,
                        ny,
                        nx,
                        &mut demand_trk,
                        &mut demand_via,
                        &mut demand_drl,
                    );
                    routed[ti] = Some(rt);
                }
            }
        }

        // Check grid conflicts + completeness.
        let missing_any = routed.iter().any(|r| r.is_none());
        let (mut bad_tasks, mut bump_cells) = detect_conflicts(&tasks, &routed, &sfield);

        // If grid is clean and complete, run real in-process ExactDRC as final gate!
        if bad_tasks.is_empty() && !missing_any {
            let (cand_tracks, cand_vias) = assemble_primitives(&routed, &fanout, &plane_plan);
            let drc = run_exact_drc(board, &cand_tracks, &cand_vias);
            if drc.is_clean() {
                conflicts_remaining = 0;
                break;
            }
            // Feedback ExactDRC violations into PathFinder rip-up & history penalties.
            let mut offending_nets: HashSet<String> = HashSet::new();
            for v in &drc.violations {
                if !v.net_a.is_empty() {
                    offending_nets.insert(v.net_a.clone());
                }
                if !v.net_b.is_empty() {
                    offending_nets.insert(v.net_b.clone());
                }
                let (gx, gy) = sfield.xy_to_grid(v.x, v.y);
                for l in 0..nl {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            bump_cells.push((l, gx + dx, gy + dy));
                        }
                    }
                }
            }
            for (ti, task) in tasks.iter().enumerate() {
                if offending_nets.contains(&task.net_name) {
                    bad_tasks.insert(ti);
                }
            }
        }

        let missing_count = routed.iter().filter(|r| r.is_none()).count();
        if trace {
            eprintln!(
                "[TRACE] PF iter {} (strict={}) at {:.1} ms: routed={}/{} bad={} missing={} batches={}",
                pf_it + 1,
                strict_hard,
                t0.elapsed().as_secs_f64() * 1000.0,
                tasks.len() - missing_count,
                tasks.len(),
                bad_tasks.len(),
                missing_count,
                bplan.batches.len()
            );
        }
        let score = bad_tasks.len() + missing_count * 4;
        if strict_hard {
            let key = (missing_count, bad_tasks.len());
            if key < best_strict_key {
                best_strict_key = key;
                best_strict_routed = Some(routed.clone());
            }
            if score < best_score {
                best_score = score;
                stale_rounds = 0;
            } else {
                stale_rounds += 1;
            }
        } else {
            // In negotiated phase, track conflict progress; if conflicts drop to <= 6
            // with 0 missing edges, promote early to strict endgame to finish quickly.
            if bad_tasks.len() <= 6 && missing_count == 0 {
                in_strict_phase = true;
                best_score = usize::MAX;
                stale_rounds = 0;
            } else if pf_it >= 1 {
                if score < best_score {
                    best_score = score;
                    stale_rounds = 0;
                } else {
                    stale_rounds += 1;
                }
            }
        }
        conflicts_remaining = bad_tasks.len();
        if pf_it + 1 == cfg.max_pf_iters {
            break;
        }
        if strict_hard && stale_rounds >= 5 {
            break;
        }

        let bump_cells_empty = bump_cells.is_empty();
        // Bump history penalty on contested cells and rip up conflicting tasks.
        for (l, gx, gy) in bump_cells {
            if l < nl && gx >= 0 && gx < nx as i32 && gy >= 0 && gy < ny as i32 {
                let idx = l * plane + (gy as usize) * nx + (gx as usize);
                history[idx] += cfg.history_inc;
            }
        }
        // If any task failed to route in strict mode with no overlapping tasks, rip up only
        // local blocking tasks near each missing edge's endpoints (rather than wiping the board).
        if bad_tasks.is_empty() && missing_any {
            let local_rad = (18.0 * sfield.pitch).max(90.0);
            for (mi, mslot) in routed.iter().enumerate() {
                if mslot.is_some() {
                    continue;
                }
                let sp = pad_by_id[tasks[mi].src_pad_id.as_str()];
                let dp = pad_by_id[tasks[mi].dst_pad_id.as_str()];
                let (sgx, sgy) = sfield.xy_to_grid(sp.x, sp.y);
                let (dgx, dgy) = sfield.xy_to_grid(dp.x, dp.y);
                for &(cx, cy) in &[(sgx, sgy), (dgx, dgy)] {
                    for l in 0..nl {
                        for dy in -2..=2 {
                            for dx in -2..=2 {
                                let gx = cx + dx;
                                let gy = cy + dy;
                                if gx >= 0 && gx < nx as i32 && gy >= 0 && gy < ny as i32 {
                                    history[l * plane + (gy as usize) * nx + (gx as usize)] +=
                                        cfg.history_inc;
                                }
                            }
                        }
                    }
                }
                let mut near: Vec<(f64, usize)> = Vec::new();
                for (oi, oslot) in routed.iter().enumerate() {
                    let Some(rt) = oslot.as_ref() else { continue; };
                    if tasks[oi].net_idx == tasks[mi].net_idx {
                        continue;
                    }
                    let mut bd = f64::INFINITY;
                    for &(px, py) in &[(sp.x, sp.y), (dp.x, dp.y)] {
                        for t in &rt.tracks {
                            for w in t.points.windows(2) {
                                let dx = w[1][0] - w[0][0];
                                let dy = w[1][1] - w[0][1];
                                let l2 = dx * dx + dy * dy;
                                let d = if l2 <= 1e-12 {
                                    (px - w[0][0]).hypot(py - w[0][1])
                                } else {
                                    let tt = (((px - w[0][0]) * dx + (py - w[0][1]) * dy) / l2)
                                        .clamp(0.0, 1.0);
                                    (px - (w[0][0] + tt * dx)).hypot(py - (w[0][1] + tt * dy))
                                };
                                if d < bd {
                                    bd = d;
                                }
                            }
                        }
                    }
                    if bd <= local_rad {
                        near.push((bd, oi));
                    }
                }
                near.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                for (_, oi) in near.into_iter().take(4) {
                    bad_tasks.insert(oi);
                }
            }
            if bad_tasks.is_empty() {
                break;
            }
        }
        let mut rip_list: Vec<usize> = bad_tasks.into_iter().collect();
        rip_list.sort_unstable();
        for ti in rip_list {
            if let Some(rt) = routed[ti].take() {
                stamp_or_unstamp_host(
                    &rt,
                    -1,
                    true,
                    nl,
                    ny,
                    nx,
                    &mut demand_trk,
                    &mut demand_via,
                    &mut demand_drl,
                );
                demand_dirty = true;
            }
        }
        if !bump_cells_empty {
            demand_dirty = true;
        }
        p_fac = (p_fac * cfg.p_fac_mult).min(64.0);
    }

    // Restore best strict snapshot if the final iteration regressed in missing edges / conflicts.
    if let Some(best_r) = best_strict_routed {
        let cur_missing = routed.iter().filter(|r| r.is_none()).count();
        let (cur_bad, _) = detect_conflicts(&tasks, &routed, &sfield);
        if best_strict_key < (cur_missing, cur_bad.len()) {
            routed = best_r;
            demand_trk.fill(0);
            demand_via.fill(0);
            demand_drl.fill(0);
            for v in plane_plan.vias.iter().chain(fanout.vias.iter()) {
                let r_drl = 0.5 * v.drill
                    + 0.5 * board.rules.default_via_drill
                    + board.rules.clearance_hole_hole
                    + 0.5 * sfield.pitch;
                let drl_disk = DiskOffsets::for_radius_cells(r_drl / sfield.pitch);
                let (vx, vy) = sfield.xy_to_grid(v.x, v.y);
                for (&oy, &ox) in drl_disk.oy.iter().zip(drl_disk.ox.iter()) {
                    let gx = vx + ox;
                    let gy = vy + oy;
                    if gx >= 0 && gx < nx as i32 && gy >= 0 && gy < ny as i32 {
                        let xy = (gy as usize) * nx + (gx as usize);
                        demand_drl[xy] = demand_drl[xy].saturating_add(1);
                    }
                }
            }
            for slot in &routed {
                if let Some(rt) = slot.as_ref() {
                    stamp_or_unstamp_host(
                        rt,
                        1,
                        true,
                        nl,
                        ny,
                        nx,
                        &mut demand_trk,
                        &mut demand_via,
                        &mut demand_drl,
                    );
                }
            }
            let _ = solver.sync_demand_and_history(&demand_trk, &demand_via, &demand_drl, &history);
        }
    }

    // Closed-loop surgical ExactDRC repair pass + local missing-edge unblock pass.
    fn dist_pt_seg(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
        let dx = bx - ax;
        let dy = by - ay;
        let l2 = dx * dx + dy * dy;
        if l2 <= 1e-12 {
            return (px - ax).hypot(py - ay);
        }
        let t = (((px - ax) * dx + (py - ay) * dy) / l2).clamp(0.0, 1.0);
        let cx = ax + t * dx;
        let cy = ay + t * dy;
        (px - cx).hypot(py - cy)
    }

    // Pass A: Unblock any remaining unrouted MST edge by locally displacing blocking neighbors
    // near its endpoints, routing the missing edge first, and re-routing the displaced neighbors.
    let pass_a_t0 = Instant::now();
    for _pass_a_round in 0..2 {
        let missing_initial: Vec<usize> = (0..tasks.len()).filter(|&i| routed[i].is_none()).collect();
        if missing_initial.is_empty() || pass_a_t0.elapsed().as_secs_f64() > 25.0 {
            break;
        }
        let mut unblocked_this_round = 0usize;
        let search_rad = (18.0 * sfield.pitch).max(90.0);
        for missing_ti in missing_initial {
            if pass_a_t0.elapsed().as_secs_f64() > 25.0 {
                break;
            }
            if routed[missing_ti].is_some() {
                continue;
            }
            let m_src = pad_by_id[tasks[missing_ti].src_pad_id.as_str()];
            let m_dst = pad_by_id[tasks[missing_ti].dst_pad_id.as_str()];
            let m_net_idx = tasks[missing_ti].net_idx;

            let mut blockers: Vec<(f64, usize)> = Vec::new();
            for (oi, slot) in routed.iter().enumerate() {
                let Some(rt) = slot.as_ref() else { continue; };
                if tasks[oi].net_idx == m_net_idx {
                    continue;
                }
                let mut best_d = f64::INFINITY;
                for &(px, py, pl_slice) in &[
                    (m_src.x, m_src.y, m_src.layers.as_slice()),
                    (m_dst.x, m_dst.y, m_dst.layers.as_slice()),
                ] {
                    for t in &rt.tracks {
                        if pl_slice.contains(&t.layer) {
                            for w in t.points.windows(2) {
                                let d = dist_pt_seg(px, py, w[0][0], w[0][1], w[1][0], w[1][1]);
                                if d < best_d {
                                    best_d = d;
                                }
                            }
                        }
                    }
                    for via in &rt.vias {
                        let d = (via.x - px).hypot(via.y - py);
                        if d < best_d {
                            best_d = d;
                        }
                    }
                }
                if best_d <= search_rad {
                    blockers.push((best_d, oi));
                }
            }
            if blockers.is_empty() {
                continue;
            }
            blockers.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            blockers.truncate(8);
            let blocker_ids: Vec<usize> = blockers.into_iter().map(|(_, oi)| oi).collect();

            // Save snapshots of all blockers before attempting the swap.
            let mut saved_blockers: Vec<(usize, RoutedTask)> = Vec::with_capacity(blocker_ids.len());
            for &bi in &blocker_ids {
                if let Some(rt) = routed[bi].take() {
                    stamp_or_unstamp_host(
                        &rt,
                        -1,
                        true,
                        nl,
                        ny,
                        nx,
                        &mut demand_trk,
                        &mut demand_via,
                        &mut demand_drl,
                    );
                    saved_blockers.push((bi, rt));
                }
            }

            // Build order: missing task FIRST, then each displaced blocker.
            let mut order = Vec::with_capacity(1 + saved_blockers.len());
            order.push(missing_ti);
            for &(bi, _) in &saved_blockers {
                order.push(bi);
            }

            let mut newly_routed: Vec<(usize, RoutedTask)> = Vec::new();
            let mut all_ok = true;
            for ti in order {
                let task = &tasks[ti];
                let eff_w = net_effective_width
                    .get(&task.net_idx)
                    .copied()
                    .unwrap_or(task.width);
                let bkey = ResidentStaticManager::bucket_key_for(board, eff_w, task.clearance);
                if static_mgr
                    .activate_net(&mut solver, board, &sfield, &fanout, &plane_plan, task.net_idx, bkey)
                    .is_err()
                {
                    all_ok = false;
                    break;
                }
                let mut same_net_indices = Vec::new();
                for (oi, slot) in routed.iter().enumerate() {
                    if tasks[oi].net_idx == task.net_idx {
                        if let Some(rt) = slot.as_ref() {
                            stamp_or_unstamp_host(
                                rt,
                                -1,
                                false,
                                nl,
                                ny,
                                nx,
                                &mut demand_trk,
                                &mut demand_via,
                                &mut demand_drl,
                            );
                            same_net_indices.push(oi);
                        }
                    }
                }
                let (src_xy, src_layers) = anchor_of(&task.src_pad_id);
                let (dst_xy, dst_layers) = anchor_of(&task.dst_pad_id);
                let (sgx, sgy) = sfield.xy_to_grid(src_xy[0], src_xy[1]);
                let (dgx, dgy) = sfield.xy_to_grid(dst_xy[0], dst_xy[1]);
                let sources: Vec<(usize, i32, i32)> = src_layers
                    .iter()
                    .copied()
                    .filter(|&l| l < nl)
                    .map(|l| (l, sgx, sgy))
                    .collect();
                let targets: Vec<(usize, i32, i32)> = dst_layers
                    .iter()
                    .copied()
                    .filter(|&l| l < nl)
                    .map(|l| (l, dgx, dgy))
                    .collect();
                let _ = solver.sync_demand_and_history(
                    &demand_trk,
                    &demand_via,
                    &demand_drl,
                    &history,
                );
                let mut maybe_path = None;
                for &m_cells in &[40i32, 100, i32::MAX / 4] {
                    let roi = if m_cells >= i32::MAX / 8 {
                        (0, 0, (nx as i32) - 1, (ny as i32) - 1)
                    } else {
                        (
                            (sgx.min(dgx) - m_cells).max(0),
                            (sgy.min(dgy) - m_cells).max(0),
                            (sgx.max(dgx) + m_cells).min((nx as i32) - 1),
                            (sgy.max(dgy) + m_cells).min((ny as i32) - 1),
                        )
                    };
                    let roi_iters = cfg
                        .max_wf_iters
                        .min(((roi.2 - roi.0 + roi.3 - roi.1) as usize) * 2 + 128)
                        .max(128);
                    if let Ok(Some(p)) = solver.solve_connection_roi(
                        cfg.kernel_mode,
                        &sources,
                        &targets,
                        roi,
                        cfg.via_cost,
                        p_fac,
                        true,
                        roi_iters,
                        None,
                        None,
                        None,
                    ) {
                        maybe_path = Some(p);
                        break;
                    }
                }
                for &oi in &same_net_indices {
                    if let Some(rt) = routed[oi].as_ref() {
                        stamp_or_unstamp_host(
                            rt,
                            1,
                            false,
                            nl,
                            ny,
                            nx,
                            &mut demand_trk,
                            &mut demand_via,
                            &mut demand_drl,
                        );
                    }
                }
                if let Some(path) = maybe_path {
                    let (tracks, vias) = lattice_path_to_primitives(
                        &task.net_name,
                        &path,
                        Some(src_xy),
                        dst_xy,
                        &sfield,
                        task.width,
                        board.rules.default_via_diameter,
                        board.rules.default_via_drill,
                    );
                    let mut center_cells = path.steps.clone();
                    center_cells.sort_unstable();
                    center_cells.dedup();
                    if let Ok(new_rt) = build_routed_task_halos(
                        tracks,
                        vias,
                        center_cells,
                        task.width,
                        task.clearance.max(board.rules.clearance_track_track),
                        task.clearance.max(board.rules.clearance_via_track),
                        board.rules.clearance_hole_track,
                        board.rules.default_via_diameter,
                        board.rules.default_via_drill,
                        board.rules.clearance_via_via,
                        board.rules.clearance_hole_hole,
                        &sfield,
                        &mut solver,
                    ) {
                        stamp_or_unstamp_host(
                            &new_rt,
                            1,
                            true,
                            nl,
                            ny,
                            nx,
                            &mut demand_trk,
                            &mut demand_via,
                            &mut demand_drl,
                        );
                        routed[ti] = Some(new_rt.clone());
                        newly_routed.push((ti, new_rt));
                    } else {
                        all_ok = false;
                        break;
                    }
                } else {
                    all_ok = false;
                    break;
                }
            }

            if all_ok {
                unblocked_this_round += 1;
            } else {
                for (ti, new_rt) in newly_routed.into_iter().rev() {
                    routed[ti] = None;
                    stamp_or_unstamp_host(
                        &new_rt,
                        -1,
                        true,
                        nl,
                        ny,
                        nx,
                        &mut demand_trk,
                        &mut demand_via,
                        &mut demand_drl,
                    );
                }
                for (bi, saved_rt) in saved_blockers {
                    stamp_or_unstamp_host(
                        &saved_rt,
                        1,
                        true,
                        nl,
                        ny,
                        nx,
                        &mut demand_trk,
                        &mut demand_via,
                        &mut demand_drl,
                    );
                    routed[bi] = Some(saved_rt);
                }
            }
        }
        if unblocked_this_round == 0 {
            break;
        }
    }

    // Pass A2: Multi-source island reconnect for any remaining unrouted MST edge on multi-pin nets.
    {
        let pass_a2_t0 = Instant::now();
        let still_missing: Vec<usize> = (0..tasks.len()).filter(|&i| routed[i].is_none()).collect();
        for ti in still_missing {
            if pass_a2_t0.elapsed().as_secs_f64() > 15.0 {
                break;
            }
            let task = &tasks[ti];
            let net = &board.nets[task.net_idx];
            if net.pad_ids.len() < 3 {
                continue;
            }
            // Build connectivity among net's pads using currently routed tasks of this net.
            let mut pad_to_local: HashMap<&str, usize> = HashMap::new();
            for (li, pid) in net.pad_ids.iter().enumerate() {
                pad_to_local.insert(pid.as_str(), li);
            }
            let n_p = net.pad_ids.len();
            let mut uf: Vec<usize> = (0..n_p).collect();
            let find_u = |uf: &mut [usize], mut x: usize| -> usize {
                while uf[x] != x {
                    uf[x] = uf[uf[x]];
                    x = uf[x];
                }
                x
            };
            for (oi, slot) in routed.iter().enumerate() {
                if tasks[oi].net_idx == task.net_idx && slot.is_some() {
                    if let (Some(&a), Some(&b)) = (
                        pad_to_local.get(tasks[oi].src_pad_id.as_str()),
                        pad_to_local.get(tasks[oi].dst_pad_id.as_str()),
                    ) {
                        let ra = find_u(&mut uf, a);
                        let rb = find_u(&mut uf, b);
                        if ra != rb {
                            uf[rb] = ra;
                        }
                    }
                }
            }
            let (Some(&su), Some(&du)) = (
                pad_to_local.get(task.src_pad_id.as_str()),
                pad_to_local.get(task.dst_pad_id.as_str()),
            ) else {
                continue;
            };
            let rs = find_u(&mut uf, su);
            let rd = find_u(&mut uf, du);
            if rs == rd {
                continue;
            }

            let mut sources: Vec<(usize, i32, i32)> = Vec::new();
            let mut targets: Vec<(usize, i32, i32)> = Vec::new();
            let mut min_gx = i32::MAX;
            let mut min_gy = i32::MAX;
            let mut max_gx = i32::MIN;
            let mut max_gy = i32::MIN;
            let mut add_seed = |dst_vec: &mut Vec<(usize, i32, i32)>, l: usize, gx: i32, gy: i32| {
                if l < nl && gx >= 0 && gx < nx as i32 && gy >= 0 && gy < ny as i32 {
                    dst_vec.push((l, gx, gy));
                    min_gx = min_gx.min(gx);
                    min_gy = min_gy.min(gy);
                    max_gx = max_gx.max(gx);
                    max_gy = max_gy.max(gy);
                }
            };
            for (li, pid) in net.pad_ids.iter().enumerate() {
                let r = find_u(&mut uf, li);
                let (xy, ls) = anchor_of(pid);
                let (gx, gy) = sfield.xy_to_grid(xy[0], xy[1]);
                if r == rs {
                    for l in ls {
                        add_seed(&mut sources, l, gx, gy);
                    }
                } else if r == rd {
                    for l in ls {
                        add_seed(&mut targets, l, gx, gy);
                    }
                }
            }
            for (oi, slot) in routed.iter().enumerate() {
                if tasks[oi].net_idx != task.net_idx {
                    continue;
                }
                let Some(rt) = slot.as_ref() else { continue; };
                if let Some(&loc) = pad_to_local.get(tasks[oi].src_pad_id.as_str()) {
                    let r = find_u(&mut uf, loc);
                    if r == rs {
                        for &(l, gx, gy) in &rt.center_cells {
                            add_seed(&mut sources, l, gx, gy);
                        }
                    } else if r == rd {
                        for &(l, gx, gy) in &rt.center_cells {
                            add_seed(&mut targets, l, gx, gy);
                        }
                    }
                }
            }
            sources.sort_unstable();
            sources.dedup();
            targets.sort_unstable();
            targets.dedup();
            if sources.is_empty() || targets.is_empty() {
                continue;
            }

            let eff_w = net_effective_width
                .get(&task.net_idx)
                .copied()
                .unwrap_or(task.width);
            let bkey = ResidentStaticManager::bucket_key_for(board, eff_w, task.clearance);
            if static_mgr
                .activate_net(&mut solver, board, &sfield, &fanout, &plane_plan, task.net_idx, bkey)
                .is_err()
            {
                continue;
            }

            let mut same_net_indices = Vec::new();
            for (oi, slot) in routed.iter().enumerate() {
                if tasks[oi].net_idx == task.net_idx {
                    if let Some(rt) = slot.as_ref() {
                        stamp_or_unstamp_host(
                            rt,
                            -1,
                            false,
                            nl,
                            ny,
                            nx,
                            &mut demand_trk,
                            &mut demand_via,
                            &mut demand_drl,
                        );
                        same_net_indices.push(oi);
                    }
                }
            }

            let _ = solver.sync_demand_and_history(
                &demand_trk,
                &demand_via,
                &demand_drl,
                &history,
            );

            let mut maybe_path = None;
            for &m_cells in &[40i32, 120, i32::MAX / 4] {
                let roi = if m_cells >= i32::MAX / 8 {
                    (0, 0, (nx as i32) - 1, (ny as i32) - 1)
                } else {
                    (
                        (min_gx - m_cells).max(0),
                        (min_gy - m_cells).max(0),
                        (max_gx + m_cells).min((nx as i32) - 1),
                        (max_gy + m_cells).min((ny as i32) - 1),
                    )
                };
                let roi_iters = cfg
                    .max_wf_iters
                    .min(((roi.2 - roi.0 + roi.3 - roi.1) as usize) * 2 + 128)
                    .max(128);
                if let Ok(Some(p)) = solver.solve_connection_roi(
                    cfg.kernel_mode,
                    &sources,
                    &targets,
                    roi,
                    cfg.via_cost,
                    p_fac,
                    true,
                    roi_iters,
                    None,
                    None,
                    None,
                ) {
                    maybe_path = Some(p);
                    break;
                }
            }

            for &oi in &same_net_indices {
                if let Some(rt) = routed[oi].as_ref() {
                    stamp_or_unstamp_host(
                        rt,
                        1,
                        false,
                        nl,
                        ny,
                        nx,
                        &mut demand_trk,
                        &mut demand_via,
                        &mut demand_drl,
                    );
                }
            }

            if let Some(path) = maybe_path {
                if !path.steps.is_empty() {
                    let s0 = path.steps[0];
                    let e0 = *path.steps.last().unwrap();
                    let snap_to_anchor = |gx: i32, gy: i32| -> [f64; 2] {
                        for pid in &net.pad_ids {
                            let (axy, _) = anchor_of(pid);
                            if sfield.xy_to_grid(axy[0], axy[1]) == (gx, gy) {
                                return axy;
                            }
                        }
                        sfield.grid_to_xy(gx, gy)
                    };
                    let sxy = snap_to_anchor(s0.1, s0.2);
                    let exy = snap_to_anchor(e0.1, e0.2);
                    let (tracks, vias) = lattice_path_to_primitives(
                        &task.net_name,
                        &path,
                        Some(sxy),
                        exy,
                        &sfield,
                        task.width,
                        board.rules.default_via_diameter,
                        board.rules.default_via_drill,
                    );
                    let mut center_cells = path.steps.clone();
                    center_cells.sort_unstable();
                    center_cells.dedup();
                    if let Ok(new_rt) = build_routed_task_halos(
                        tracks,
                        vias,
                        center_cells,
                        task.width,
                        task.clearance.max(board.rules.clearance_track_track),
                        task.clearance.max(board.rules.clearance_via_track),
                        board.rules.clearance_hole_track,
                        board.rules.default_via_diameter,
                        board.rules.default_via_drill,
                        board.rules.clearance_via_via,
                        board.rules.clearance_hole_hole,
                        &sfield,
                        &mut solver,
                    ) {
                        stamp_or_unstamp_host(
                            &new_rt,
                            1,
                            true,
                            nl,
                            ny,
                            nx,
                            &mut demand_trk,
                            &mut demand_via,
                            &mut demand_drl,
                        );
                        routed[ti] = Some(new_rt);
                    }
                }
            }
        }
    }

    // Pass B: Closed-loop surgical ExactDRC repair pass over ALL remaining clearance/edge
    // violations (no `.take(6)` cap), unstamping same-net siblings during reroute and using
    // per-round failed-attempt memoization.
    let mut failed_attempts: HashSet<(usize, i64, i64)> = HashSet::new();
    let pass_b_t0 = Instant::now();

    for _repair_round in 0..48 {
        if pass_b_t0.elapsed().as_secs_f64() > 30.0 {
            break;
        }
        let (cand_tracks, cand_vias) = assemble_primitives(&routed, &fanout, &plane_plan);
        let cur_drc = run_exact_drc(board, &cand_tracks, &cand_vias);
        let cur_clr = cur_drc.clearance_violations + cur_drc.edge_violations;
        if cur_clr == 0 {
            break;
        }
        let cur_total = cur_clr + cur_drc.dangling_count + cur_drc.unconnected_count;

        let clr_viols: Vec<_> = cur_drc
            .violations
            .iter()
            .filter(|v| {
                let c = v.category.to_ascii_lowercase();
                let s = v.sub_type.to_ascii_lowercase();
                c.contains("clearance")
                    || c.contains("edge")
                    || s.contains("clearance")
                    || s.contains("edge")
                    || s.contains("track")
                    || s.contains("via")
                    || s.contains("hole")
                    || s.contains("slot")
            })
            .collect();
        if clr_viols.is_empty() {
            break;
        }

        let mut improved_any = false;
        'viol_loop: for v in clr_viols {
            let vb_x = (v.x / 4.0).round() as i64;
            let vb_y = (v.y / 4.0).round() as i64;
            let mut cands: Vec<(f64, usize)> = Vec::new();
            for (ti, slot) in routed.iter().enumerate() {
                let Some(rt) = slot.as_ref() else { continue; };
                let tnet = &tasks[ti].net_name;
                if *tnet != v.net_a && *tnet != v.net_b {
                    continue;
                }
                let d_via = rt
                    .vias
                    .iter()
                    .map(|via| (via.x - v.x).hypot(via.y - v.y))
                    .fold(f64::INFINITY, f64::min);
                let d_trk = rt
                    .tracks
                    .iter()
                    .flat_map(|t| t.points.windows(2))
                    .map(|w| dist_pt_seg(v.x, v.y, w[0][0], w[0][1], w[1][0], w[1][1]))
                    .fold(f64::INFINITY, f64::min);
                let d = d_via.min(d_trk);
                if d.is_finite() {
                    cands.push((d, ti));
                }
            }
            cands.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            cands.truncate(4);

            for &(_, ti) in &cands {
                if failed_attempts.contains(&(ti, vb_x, vb_y)) {
                    continue;
                }
                let Some(saved_rt) = routed[ti].take() else {
                    continue;
                };
                stamp_or_unstamp_host(
                    &saved_rt,
                    -1,
                    true,
                    nl,
                    ny,
                    nx,
                    &mut demand_trk,
                    &mut demand_via,
                    &mut demand_drl,
                );

                let task = &tasks[ti];
                let eff_w = net_effective_width
                    .get(&task.net_idx)
                    .copied()
                    .unwrap_or(task.width);
                let bkey = ResidentStaticManager::bucket_key_for(board, eff_w, task.clearance);
                if static_mgr
                    .activate_net(&mut solver, board, &sfield, &fanout, &plane_plan, task.net_idx, bkey)
                    .is_err()
                {
                    stamp_or_unstamp_host(
                        &saved_rt,
                        1,
                        true,
                        nl,
                        ny,
                        nx,
                        &mut demand_trk,
                        &mut demand_via,
                        &mut demand_drl,
                    );
                    routed[ti] = Some(saved_rt);
                    continue;
                }

                // Unstamp same-net sibling copper so multi-pin nets are not blocked by themselves!
                let mut same_net_indices = Vec::new();
                for (oi, slot) in routed.iter().enumerate() {
                    if tasks[oi].net_idx == task.net_idx {
                        if let Some(rt) = slot.as_ref() {
                            stamp_or_unstamp_host(
                                rt,
                                -1,
                                false,
                                nl,
                                ny,
                                nx,
                                &mut demand_trk,
                                &mut demand_via,
                                &mut demand_drl,
                            );
                            same_net_indices.push(oi);
                        }
                    }
                }

                let (src_xy, src_layers) = anchor_of(&task.src_pad_id);
                let (dst_xy, dst_layers) = anchor_of(&task.dst_pad_id);
                let (sgx, sgy) = sfield.xy_to_grid(src_xy[0], src_xy[1]);
                let (dgx, dgy) = sfield.xy_to_grid(dst_xy[0], dst_xy[1]);
                let sources: Vec<(usize, i32, i32)> = src_layers
                    .iter()
                    .copied()
                    .filter(|&l| l < nl)
                    .map(|l| (l, sgx, sgy))
                    .collect();
                let targets: Vec<(usize, i32, i32)> = dst_layers
                    .iter()
                    .copied()
                    .filter(|&l| l < nl)
                    .map(|l| (l, dgx, dgy))
                    .collect();

                let (vgx, vgy) = sfield.xy_to_grid(v.x, v.y);
                let mut accepted = false;
                'rad_loop: for &rad in &[2i32, 4i32] {
                    let mut injected_trk = Vec::new();
                    let mut injected_via = Vec::new();
                    for dy in -rad..=rad {
                        for dx in -rad..=rad {
                            let gx = vgx + dx;
                            let gy = vgy + dy;
                            if gx < 0 || gx >= nx as i32 || gy < 0 || gy >= ny as i32 {
                                continue;
                            }
                            let xy = (gy as usize) * nx + (gx as usize);
                            demand_via[xy] = demand_via[xy].saturating_add(1);
                            injected_via.push(xy);
                            for l in 0..nl {
                                let idx = l * plane + xy;
                                demand_trk[idx] = demand_trk[idx].saturating_add(1);
                                injected_trk.push(idx);
                                history[idx] += 4.0 * cfg.history_inc;
                            }
                        }
                    }

                    let _ = solver.sync_demand_and_history(
                        &demand_trk,
                        &demand_via,
                        &demand_drl,
                        &history,
                    );

                    for &m_cells in &[40i32, 100, i32::MAX / 4] {
                        let roi = if m_cells >= i32::MAX / 8 {
                            (0, 0, (nx as i32) - 1, (ny as i32) - 1)
                        } else {
                            (
                                (sgx.min(dgx) - m_cells).max(0),
                                (sgy.min(dgy) - m_cells).max(0),
                                (sgx.max(dgx) + m_cells).min((nx as i32) - 1),
                                (sgy.max(dgy) + m_cells).min((ny as i32) - 1),
                            )
                        };
                        let roi_iters = cfg
                            .max_wf_iters
                            .min(((roi.2 - roi.0 + roi.3 - roi.1) as usize) * 2 + 128)
                            .max(128);
                        if let Ok(Some(path)) = solver.solve_connection_roi(
                            cfg.kernel_mode,
                            &sources,
                            &targets,
                            roi,
                            cfg.via_cost,
                            p_fac,
                            true,
                            roi_iters,
                            None,
                            None,
                            None,
                        ) {
                            let (tracks, vias) = lattice_path_to_primitives(
                                &task.net_name,
                                &path,
                                Some(src_xy),
                                dst_xy,
                                &sfield,
                                task.width,
                                board.rules.default_via_diameter,
                                board.rules.default_via_drill,
                            );
                            let mut center_cells = path.steps.clone();
                            center_cells.sort_unstable();
                            center_cells.dedup();
                            if let Ok(new_rt) = build_routed_task_halos(
                                tracks,
                                vias,
                                center_cells,
                                task.width,
                                task.clearance.max(board.rules.clearance_track_track),
                                task.clearance.max(board.rules.clearance_via_track),
                                board.rules.clearance_hole_track,
                                board.rules.default_via_diameter,
                                board.rules.default_via_drill,
                                board.rules.clearance_via_via,
                                board.rules.clearance_hole_hole,
                                &sfield,
                                &mut solver,
                            ) {
                                routed[ti] = Some(new_rt);
                                let (t2, v2) = assemble_primitives(&routed, &fanout, &plane_plan);
                                let new_drc = run_exact_drc(board, &t2, &v2);
                                let new_clr = new_drc.clearance_violations + new_drc.edge_violations;
                                let new_total =
                                    new_clr + new_drc.dangling_count + new_drc.unconnected_count;
                                if new_clr < cur_clr && new_total <= cur_total {
                                    accepted = true;
                                } else {
                                    routed[ti] = None;
                                }
                            }
                            break;
                        }
                    }

                    // Remove temporary exclusion halo.
                    for idx in injected_trk {
                        demand_trk[idx] = (demand_trk[idx] - 1).max(0);
                    }
                    for xy in injected_via {
                        demand_via[xy] = (demand_via[xy] - 1).max(0);
                    }
                    if accepted {
                        break 'rad_loop;
                    }
                }

                // Restore same-net sibling halos before finalizing this task's demand stamp.
                for &oi in &same_net_indices {
                    if let Some(rt) = routed[oi].as_ref() {
                        stamp_or_unstamp_host(
                            rt,
                            1,
                            false,
                            nl,
                            ny,
                            nx,
                            &mut demand_trk,
                            &mut demand_via,
                            &mut demand_drl,
                        );
                    }
                }

                if accepted {
                    let new_rt_ref = routed[ti].as_ref().unwrap();
                    stamp_or_unstamp_host(
                        new_rt_ref,
                        1,
                        true,
                        nl,
                        ny,
                        nx,
                        &mut demand_trk,
                        &mut demand_via,
                        &mut demand_drl,
                    );
                    failed_attempts.clear();
                    improved_any = true;
                    break 'viol_loop;
                }
                failed_attempts.insert((ti, vb_x, vb_y));
                stamp_or_unstamp_host(
                    &saved_rt,
                    1,
                    true,
                    nl,
                    ny,
                    nx,
                    &mut demand_trk,
                    &mut demand_via,
                    &mut demand_drl,
                );
                routed[ti] = Some(saved_rt);
            }
        }
        if !improved_any {
            break;
        }
    }

    let (mut tracks, mut vias) = assemble_primitives(&routed, &fanout, &plane_plan);
    let (smooth_segments_before, smooth_segments_after, smooth_vias_before, smooth_vias_after) =
        smooth_route(
            board,
            &mut tracks,
            &mut vias,
            cfg.enable_post_smooth,
            cfg.enable_via_reduction,
        );

    let mut drc = run_exact_drc(board, &tracks, &vias);
    if drc.clearance_violations > 0 || drc.edge_violations > 0 || drc.dangling_count > 0 {
        drc = legalize_zero_drc(board, &mut tracks, &mut vias);
    }
    let total_nets = board
        .nets
        .iter()
        .filter(|n| n.pad_ids.len() >= 2)
        .count();
    let (completed_nets, _) = analyze_net_connectivity(board, &tracks, &vias);
    let routed_signal_tasks = routed.iter().filter(|r| r.is_some()).count();
    let connectivity = compute_connectivity_summary(
        board,
        &tracks,
        &vias,
        plane_exempt_tasks,
        total_board_tasks,
        routed_signal_tasks,
    );

    let deterministic_sha256 = route_fingerprint(&tracks, &vias);
    let gpu_device_name = solver.device_name().to_owned();
    let gpu_wavefront_launches = solver.wavefront_launches;
    let gpu_demand_kernel_launches = solver.demand_launches;
    let vram_cap_mb = solver.cap_mb();
    let vram_peak_tracked_bytes = solver.peak_tracked_bytes();
    let vram_free_before_bytes = solver.vram_free_before;

    // Extract context clone for post-drop VRAM verification, then drop all device buffers cleanly.
    let ctx_check = solver.ctx.clone();
    drop(solver);
    let _ = ctx_check.synchronize();
    let (vram_free_after_usize, _) = ctx_check.mem_info().map_err(EngineError::Cuda)?;
    drop(ctx_check);

    Ok(EngineRouteResult {
        tracks,
        vias,
        preserved_locked_tracks: board.locked_tracks.clone(),
        preserved_locked_vias: board.locked_vias.clone(),
        locked_copper_sanitized: false,
        completed_nets,
        total_nets,
        conflicts_remaining,
        pf_iters_run,
        gpu_device_name,
        gpu_wavefront_launches,
        gpu_demand_kernel_launches,
        vram_cap_mb,
        vram_peak_tracked_bytes,
        vram_free_before_bytes,
        vram_free_after_bytes: vram_free_after_usize as u64,
        smooth_segments_before,
        smooth_segments_after,
        smooth_vias_before,
        smooth_vias_after,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        drc,
        plane_access: plane_plan.summary,
        connectivity,
        deterministic_sha256,
    })
}

fn assemble_primitives(
    routed: &[Option<RoutedTask>],
    fanout: &Stage1Fanout,
    plane_plan: &PlaneAccessPlan,
) -> (Vec<EngineTrack>, Vec<EngineVia>) {
    let mut tracks = plane_plan.tracks.clone();
    let mut vias = plane_plan.vias.clone();
    tracks.extend(fanout.tracks.iter().cloned());
    vias.extend(fanout.vias.iter().cloned());
    for slot in routed.iter().flatten() {
        tracks.extend(slot.tracks.iter().cloned());
        vias.extend(slot.vias.iter().cloned());
    }
    (tracks, vias)
}

/// Compose host `history` multiplier with a non-negative, guide soft-potential
/// plane delta (zero allocation & `None` when no guide is active).
pub fn compose_guide_history(
    history: &[f32],
    nl: usize,
    plane_delta: &[f32],
    allowed_layers: &[usize],
) -> Option<Vec<f32>> {
    let plane = if nl == 0 { 0 } else { history.len() / nl };
    if plane == 0 || history.len() != nl * plane || plane_delta.len() != plane {
        return None;
    }
    let mut composed = history.to_vec();
    for l in 0..nl {
        if !allowed_layers.is_empty() && !allowed_layers.contains(&l) {
            continue;
        }
        let base = l * plane;
        for xy in 0..plane {
            let d = plane_delta[xy];
            if d > 0.0 {
                composed[base + xy] *= 1.0 + d;
            }
        }
    }
    Some(composed)
}
